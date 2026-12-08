#include "fd.h"
#include "denise_elastic_psv_migration.h"
#ifdef DENISE_ENABLE_CUDA_M9_MODE2
#include "denise_cuda_m9_migration.h"
#endif
#include "denise_elastic_psv_migration_mpi.h"
#include "denise_elastic_psv_image_conditioning.h"
#include "denise_elastic_psv_lsrtm.h"
#include "denise_elastic_psv_lsrtm_mpi.h"
#include "denise_elastic_psv_rfwi.h"
#include "denise_revision.h"
#ifdef DENISE_ENABLE_CUDA_M9_MODE2
#include "denise_cuda_m9_lsrtm.h"
#endif

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <sys/stat.h>

/*
 * Production-file adapter for the clean M9c MODE=2 path.  This file performs
 * only strict model/acquisition/prepared-data I/O.  The numerical operation is
 * delegated to denise_elastic_psv_migrate(), which in turn owns M9b-1 contexts.
 */

struct mode2_source {
    int i;
    int j;
    int type;
    float *samples;
};

static char mode2_error[1024];

static int mode2_fail(const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(mode2_error, sizeof(mode2_error), format, arguments);
    va_end(arguments);
    return -1;
}

const char *denise_elastic_psv_migration_mode2_last_error(void) {
    return mode2_error[0] ? mode2_error : "no M9c MODE=2 error";
}

static int checked_product(size_t left, size_t right, size_t *product) {
    if (left != 0u && right > SIZE_MAX / left) return -1;
    *product = left * right;
    return 0;
}

static int make_path(char *path, size_t capacity, const char *format,
                     const char *prefix, int shot) {
    int written;
    if (!prefix || !prefix[0]) return mode2_fail("M9c file prefix is empty");
    written = snprintf(path, capacity, format, prefix, shot);
    if (written < 0 || (size_t)written >= capacity)
        return mode2_fail("M9c path constructed from prefix '%s' is too long", prefix);
    return 0;
}

static int exact_file_bytes(FILE *stream, const char *path, size_t expected) {
    long actual;
    if (fseek(stream, 0L, SEEK_END) != 0 || (actual = ftell(stream)) < 0
        || fseek(stream, 0L, SEEK_SET) != 0)
        return mode2_fail("M9c cannot determine exact size of %s", path);
    if ((uintmax_t)actual != (uintmax_t)expected)
        return mode2_fail("M9c file %s has %ld bytes; expected exactly %lu",
                          path, actual, (unsigned long)expected);
    return 0;
}

static int read_float_file(const char *path, size_t count, float **values) {
    FILE *stream = NULL;
    size_t bytes;
    *values = NULL;
    if (checked_product(count, sizeof(float), &bytes) != 0)
        return mode2_fail("M9c float input size overflows for %s", path);
    stream = fopen(path, "rb");
    if (!stream) return mode2_fail("M9c cannot open %s: %s", path, strerror(errno));
    if (exact_file_bytes(stream, path, bytes) != 0) goto failure;
    *values = (float *)malloc(bytes ? bytes : 1u);
    if (!*values) {
        mode2_fail("M9c cannot allocate %lu bytes for %s", (unsigned long)bytes, path);
        goto failure;
    }
    if (count && fread(*values, sizeof(float), count, stream) != count) {
        mode2_fail("M9c short read from %s", path);
        goto failure;
    }
    if (fclose(stream) != 0) {
        stream = NULL;
        mode2_fail("M9c close failed for %s", path);
        goto failure;
    }
    return 0;
failure:
    if (stream) fclose(stream);
    free(*values);
    *values = NULL;
    return -1;
}

static int finite_float_array(const float *values, size_t count, const char *name) {
    size_t index;
    for (index = 0; index < count; ++index)
        if (!isfinite(values[index]))
            return mode2_fail("M9c %s contains NaN or Inf at flat sample %lu",
                              name, (unsigned long)index);
    return 0;
}

static int read_model_grid(const char *prefix, const char *suffix,
                           int nx, int ny, float **row_major) {
    char path[1024];
    float *file_order = NULL;
    size_t cells;
    int written;
    int i, j;
    if (checked_product((size_t)nx, (size_t)ny, &cells) != 0)
        return mode2_fail("M9c NX*NY overflows while reading model");
    written = snprintf(path, sizeof(path), "%s.%s", prefix, suffix);
    if (written < 0 || (size_t)written >= sizeof(path))
        return mode2_fail("M9c model path for %s is too long", suffix);
    if (read_float_file(path, cells, &file_order) != 0) return -1;
    if (finite_float_array(file_order, cells, path) != 0) {
        free(file_order);
        return -1;
    }
    *row_major = (float *)malloc(cells * sizeof(float));
    if (!*row_major) {
        free(file_order);
        return mode2_fail("M9c cannot allocate row-major model grid %s", path);
    }
    /* DENISE model files are x-major (i outer, j inner); M9b-1 is [y][x]. */
    for (i = 0; i < nx; ++i)
        for (j = 0; j < ny; ++j)
            (*row_major)[(size_t)j * (size_t)nx + (size_t)i] =
                file_order[(size_t)i * (size_t)ny + (size_t)j];
    free(file_order);
    return 0;
}

static int grid_index(double coordinate, double reference, float dh,
                      int extent, const char *kind, int ordinal) {
    double scaled = (coordinate + reference) / (double)dh;
    long one_based;
    if (!isfinite(scaled) || scaled < (double)LONG_MIN || scaled > (double)LONG_MAX) {
        mode2_fail("M9c %s %d coordinate is not representable", kind, ordinal);
        return -1;
    }
    /* This is the existing DENISE iround(x/DH) convention, then one conversion. */
    one_based = (long)floor(scaled + 0.5);
    if (one_based < 1 || one_based > extent) {
        mode2_fail("M9c %s %d maps outside the grid", kind, ordinal);
        return -1;
    }
    return (int)one_based - 1;
}

static int read_sources(const char *path, int expected_shots, int nx, int ny,
                        float dh, struct mode2_source **sources) {
    FILE *stream = NULL;
    char line[1024], extra;
    long declared;
    char *end;
    int shot;
    *sources = NULL;
    stream = fopen(path, "r");
    if (!stream) return mode2_fail("M9c cannot open source geometry %s: %s",
                                   path, strerror(errno));
    if (!fgets(line, sizeof(line), stream)) {
        mode2_fail("M9c source geometry %s is empty", path);
        goto failure;
    }
    errno = 0;
    declared = strtol(line, &end, 10);
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (errno || *end || declared != expected_shots || declared < 1) {
        mode2_fail("M9c source geometry declares %ld shots; expected exactly %d",
                   declared, expected_shots);
        goto failure;
    }
    *sources = (struct mode2_source *)calloc((size_t)expected_shots, sizeof(**sources));
    if (!*sources) {
        mode2_fail("M9c cannot allocate source metadata");
        goto failure;
    }
    for (shot = 0; shot < expected_shots; ++shot) {
        double x, z, y, shift, frequency, amplitude, azimuth, type_value;
        int type;
        if (!fgets(line, sizeof(line), stream)
            || sscanf(line, "%lf %lf %lf %lf %lf %lf %lf %lf %c",
                      &x, &z, &y, &shift, &frequency, &amplitude,
                      &azimuth, &type_value, &extra) != 8) {
            mode2_fail("M9c source geometry row %d must contain exactly 8 values",
                       shot + 1);
            goto failure;
        }
        (void)z;
        if (!isfinite(type_value) || type_value < (double)INT_MIN
            || type_value > (double)INT_MAX) {
            mode2_fail("M9c shot %d source type is not a finite integer", shot + 1);
            goto failure;
        }
        type = (int)type_value;
        if (type_value != (double)type || type != 1) {
            mode2_fail("M9c shot %d has unsupported source type %.17g; explosive type 1 is required",
                       shot + 1, type_value);
            goto failure;
        }
        if (shift != 0.0 || frequency != 0.0 || amplitude != 1.0 || azimuth != 0.0) {
            mode2_fail("M9c shot %d source metadata must be neutral (tshift=0, fc=0, amp=1, azimuth=0) because the source signal is prepared",
                       shot + 1);
            goto failure;
        }
        (*sources)[shot].i = grid_index(x, 0.0, dh, nx, "source x", shot + 1);
        if ((*sources)[shot].i < 0) goto failure;
        (*sources)[shot].j = grid_index(y, 0.0, dh, ny, "source y", shot + 1);
        if ((*sources)[shot].j < 0) goto failure;
        (*sources)[shot].type = type;
    }
    while (fgets(line, sizeof(line), stream)) {
        char *cursor = line;
        while (*cursor == ' ' || *cursor == '\t' || *cursor == '\r' || *cursor == '\n') ++cursor;
        if (*cursor) {
            mode2_fail("M9c source geometry %s contains rows beyond declared shot count", path);
            goto failure;
        }
    }
    if (fclose(stream) != 0) {
        stream = NULL;
        mode2_fail("M9c close failed for source geometry %s", path);
        goto failure;
    }
    return 0;
failure:
    if (stream) fclose(stream);
    free(*sources);
    *sources = NULL;
    return -1;
}

static int read_receivers(const char *prefix, int nx, int ny, float dh,
                          const float *reference, int **receiver_i,
                          int **receiver_j, int *receiver_count) {
    char path[1024], line[1024], extra;
    FILE *stream = NULL;
    int capacity = 0, count = 0;
    int *is = NULL, *js = NULL;
    if (make_path(path, sizeof(path), "%s.dat", prefix, 0) != 0) return -1;
    stream = fopen(path, "r");
    if (!stream) return mode2_fail("M9c cannot open receiver geometry %s: %s",
                                   path, strerror(errno));
    while (fgets(line, sizeof(line), stream)) {
        double x, y;
        int i, j, prior;
        char *cursor = line;
        while (*cursor == ' ' || *cursor == '\t' || *cursor == '\r' || *cursor == '\n') ++cursor;
        if (!*cursor) continue;
        if (sscanf(line, "%lf %lf %c", &x, &y, &extra) != 2) {
            mode2_fail("M9c receiver geometry row %d must contain exactly x and y",
                       count + 1);
            goto failure;
        }
        i = grid_index(x, reference[1], dh, nx, "receiver x", count + 1);
        if (i < 0) goto failure;
        j = grid_index(y, reference[2], dh, ny, "receiver y", count + 1);
        if (j < 0) goto failure;
        for (prior = 0; prior < count; ++prior)
            if (is[prior] == i && js[prior] == j) {
                mode2_fail("M9c receiver %d duplicates receiver %d after grid mapping",
                           count + 1, prior + 1);
                goto failure;
            }
        if (count == capacity) {
            int next = capacity ? capacity * 2 : 16;
            int *new_i = (int *)realloc(is, (size_t)next * sizeof(int));
            int *new_j;
            if (!new_i) {
                mode2_fail("M9c cannot grow receiver geometry");
                goto failure;
            }
            is = new_i;
            new_j = (int *)realloc(js, (size_t)next * sizeof(int));
            if (!new_j) {
                mode2_fail("M9c cannot grow receiver geometry");
                goto failure;
            }
            js = new_j;
            capacity = next;
        }
        is[count] = i;
        js[count] = j;
        ++count;
    }
    if (ferror(stream)) {
        mode2_fail("M9c read failed for receiver geometry %s", path);
        goto failure;
    }
    if (count < 1) {
        mode2_fail("M9c receiver geometry %s contains no receivers", path);
        goto failure;
    }
    if (fclose(stream) != 0) {
        stream = NULL;
        mode2_fail("M9c close failed for receiver geometry %s", path);
        goto failure;
    }
    *receiver_i = is;
    *receiver_j = js;
    *receiver_count = count;
    return 0;
failure:
    if (stream) fclose(stream);
    free(is); free(js);
    return -1;
}

static int validate_cfl(const float *lambda, const float *mu, const float *rho,
                        size_t cells, float dh, float dt, float *vmax_out) {
    size_t cell;
    double vmax = 0.0;
    const double fd4_bound = 29.0 / 12.0;
    for (cell = 0; cell < cells; ++cell) {
        double speed2;
        if (!(rho[cell] > 0.0f) || !(mu[cell] >= 0.0f) || !isfinite(lambda[cell])
            || (mu[cell] == 0.0f && !isfinite(rho[cell])))
            return mode2_fail("M9c lambda/mu/rho model has an invalid cell at flat index %lu",
                              (unsigned long)cell);
        speed2 = ((double)lambda[cell] + 2.0 * (double)mu[cell]) / (double)rho[cell];
        if (!(speed2 > 0.0) || !isfinite(speed2))
            return mode2_fail("M9c model has invalid compressional speed at flat index %lu",
                              (unsigned long)cell);
        if (sqrt(speed2) > vmax) vmax = sqrt(speed2);
    }
    if ((double)dt * vmax * sqrt(2.0) * fd4_bound / (double)dh >= 2.0)
        return mode2_fail("M9c FD4 CFL check failed: DT=%g, vmax=%g, DH=%g",
                          (double)dt, vmax, (double)dh);
    if (vmax > FLT_MAX) return mode2_fail("M9c model vmax overflows float");
    *vmax_out = (float)vmax;
    return 0;
}

static int write_f64_file(const char *path, const double *values, size_t count) {
    FILE *stream = fopen(path, "wb");
    if (!stream) return mode2_fail("M9c cannot create temporary output %s: %s",
                                   path, strerror(errno));
    if (count && fwrite(values, sizeof(double), count, stream) != count) {
        mode2_fail("M9c short write to temporary output %s", path);
        fclose(stream);
        return -1;
    }
    if (fclose(stream) != 0)
        return mode2_fail("M9c close failed for temporary output %s", path);
    return 0;
}

/* ---------------------------------------------------------------------
 * A-1 image conditioning products (records 150-153, docs/abb_a1_rtm.md).
 * Nothing below runs while all four records are zero.
 * ------------------------------------------------------------------- */
#define A1_MAX_PRODUCTS 15
struct a1_product {
    char suffix[48];
    double *values;
    int owned;
    char final_path[1024];
    char temp_path[1024];
};
struct a1_products {
    int count;
    double epsilon;
    struct a1_product item[A1_MAX_PRODUCTS];
};

static int a1_enabled(void) {
    extern int RTM_ILLUM, RTM_IMAGE_IMPEDANCE, RTM_IMAGE_LAPLACE;
    extern float RTM_ILLUM_EPS;
    return RTM_ILLUM != 0 || RTM_ILLUM_EPS != 0.0f
        || RTM_IMAGE_IMPEDANCE != 0 || RTM_IMAGE_LAPLACE != 0;
}

static int a1_validate(void) {
    extern int RTM_ILLUM, RTM_IMAGE_IMPEDANCE, RTM_IMAGE_LAPLACE;
    extern float RTM_ILLUM_EPS;
    if (RTM_ILLUM != 0 && RTM_ILLUM != 1)
        return mode2_fail("A-1 RTM_ILLUM (record 150) must be 0 or 1");
    if (RTM_ILLUM == 1 && (!isfinite(RTM_ILLUM_EPS) || !(RTM_ILLUM_EPS > 0.0f)))
        return mode2_fail("A-1 RTM_ILLUM_EPS (record 151) must be finite and positive with RTM_ILLUM=1");
    if (RTM_ILLUM == 0 && RTM_ILLUM_EPS != 0.0f)
        return mode2_fail("A-1 RTM_ILLUM_EPS (record 151) must be 0 with RTM_ILLUM=0");
    if (RTM_IMAGE_IMPEDANCE != 0 && RTM_IMAGE_IMPEDANCE != 1)
        return mode2_fail("A-1 RTM_IMAGE_IMPEDANCE (record 152) must be 0 or 1");
    if (RTM_IMAGE_LAPLACE != 0 && RTM_IMAGE_LAPLACE != 1)
        return mode2_fail("A-1 RTM_IMAGE_LAPLACE (record 153) must be 0 or 1");
    return 0;
}

/* Product names in publication order; values are attached by a1_build.
 * Laplacian products are named <base>_lap; without compensation and
 * impedance they filter the raw pair. */
static void a1_add(struct a1_products *p, const char *name) {
    snprintf(p->item[p->count].suffix, sizeof(p->item[p->count].suffix), "%s", name);
    p->count++;
}

static int a1_plan(struct a1_products *p, const char *prefix) {
    extern int RTM_ILLUM, RTM_IMAGE_IMPEDANCE, RTM_IMAGE_LAPLACE;
    int k, bases;
    memset(p, 0, sizeof(*p));
    if (RTM_ILLUM) {
        a1_add(p, "illumination");
        a1_add(p, "image_lambda_illum");
        a1_add(p, "image_mu_illum");
    }
    if (RTM_IMAGE_IMPEDANCE) {
        a1_add(p, RTM_ILLUM ? "image_ip_illum" : "image_ip_raw");
        a1_add(p, RTM_ILLUM ? "image_is_illum" : "image_is_raw");
    }
    if (RTM_IMAGE_LAPLACE) {
        bases = p->count;
        if (bases == 0) {
            a1_add(p, "image_lambda_raw_lap");
            a1_add(p, "image_mu_raw_lap");
        } else for (k = 0; k < bases; ++k) {
            char name[48];
            if (!strcmp(p->item[k].suffix, "illumination")) continue;
            snprintf(name, sizeof(name), "%s_lap", p->item[k].suffix);
            a1_add(p, name);
        }
    }
    for (k = 0; k < p->count; ++k) {
        char format[96];
        snprintf(format, sizeof(format), "%%s.%s.bin", p->item[k].suffix);
        if (make_path(p->item[k].final_path, sizeof(p->item[k].final_path), format, prefix, 0) != 0)
            return -1;
        snprintf(format, sizeof(format), "%%s.%s.bin.tmp", p->item[k].suffix);
        if (make_path(p->item[k].temp_path, sizeof(p->item[k].temp_path), format, prefix, 0) != 0)
            return -1;
    }
    return 0;
}

static void a1_remove(const struct a1_products *p) {
    int k;
    for (k = 0; k < p->count; ++k) {
        if (p->item[k].temp_path[0]) remove(p->item[k].temp_path);
        if (p->item[k].final_path[0]) remove(p->item[k].final_path);
    }
}

static void a1_release(struct a1_products *p) {
    int k;
    for (k = 0; k < p->count; ++k)
        if (p->item[k].owned) { free(p->item[k].values); p->item[k].values = NULL; }
}

static double *a1_attach(struct a1_products *p, const char *suffix, size_t cells) {
    int k;
    for (k = 0; k < p->count; ++k)
        if (!strcmp(p->item[k].suffix, suffix)) {
            if (!p->item[k].values) {
                p->item[k].values = (double *)malloc(cells * sizeof(double));
                p->item[k].owned = 1;
                if (!p->item[k].values) { mode2_fail("A-1 cannot allocate %s", suffix); return NULL; }
            }
            return p->item[k].values;
        }
    mode2_fail("A-1 internal product %s missing", suffix);
    return NULL;
}

/* Global row-major arrays on the writing rank. w may be NULL without RTM_ILLUM. */
static int a1_build(struct a1_products *p, const double *lambda_raw, const double *mu_raw,
                    double *w, const float *lambda, const float *mu, const float *rho,
                    int nx, int ny, float dh) {
    extern int RTM_ILLUM, RTM_IMAGE_IMPEDANCE, RTM_IMAGE_LAPLACE;
    extern float RTM_ILLUM_EPS;
    size_t cells = (size_t)nx * (size_t)ny;
    const double *gl = lambda_raw, *gm = mu_raw;
    const char *tag = "raw";
    int k;
    if (RTM_ILLUM) {
        double *cl, *cm;
        for (k = 0; k < p->count; ++k)
            if (!strcmp(p->item[k].suffix, "illumination")) p->item[k].values = w;
        if (denise_elastic_psv_illumination_epsilon(w, cells, (double)RTM_ILLUM_EPS, &p->epsilon) != 0)
            return mode2_fail("%s", denise_elastic_psv_image_conditioning_last_error());
        cl = a1_attach(p, "image_lambda_illum", cells);
        cm = a1_attach(p, "image_mu_illum", cells);
        if (!cl || !cm) return -1;
        if (denise_elastic_psv_image_compensate(lambda_raw, w, p->epsilon, cells, cl) != 0
            || denise_elastic_psv_image_compensate(mu_raw, w, p->epsilon, cells, cm) != 0)
            return mode2_fail("%s", denise_elastic_psv_image_conditioning_last_error());
        gl = cl; gm = cm; tag = "illum";
    }
    if (RTM_IMAGE_IMPEDANCE) {
        char ip_name[32], is_name[32];
        double *ip, *is;
        snprintf(ip_name, sizeof(ip_name), "image_ip_%s", tag);
        snprintf(is_name, sizeof(is_name), "image_is_%s", tag);
        ip = a1_attach(p, ip_name, cells);
        is = a1_attach(p, is_name, cells);
        if (!ip || !is) return -1;
        if (denise_elastic_psv_image_impedance(gl, gm, lambda, mu, rho, cells, ip, is) != 0)
            return mode2_fail("%s", denise_elastic_psv_image_conditioning_last_error());
    }
    if (RTM_IMAGE_LAPLACE) {
        for (k = 0; k < p->count; ++k) {
            const char *suffix = p->item[k].suffix;
            size_t length = strlen(suffix);
            char source[48];
            const double *input = NULL;
            int m;
            if (length < 5 || strcmp(suffix + length - 4, "_lap")) continue;
            if (length - 4 >= sizeof(source)) return mode2_fail("A-1 internal name overflow");
            memcpy(source, suffix, length - 4); source[length - 4] = '\0';
            if (!strcmp(source, "image_lambda_raw")) input = lambda_raw;
            else if (!strcmp(source, "image_mu_raw")) input = mu_raw;
            else for (m = 0; m < p->count; ++m)
                if (!strcmp(p->item[m].suffix, source)) input = p->item[m].values;
            if (!input) return mode2_fail("A-1 Laplacian source %s missing", source);
            if (!a1_attach(p, suffix, cells)) return -1;
            if (denise_elastic_psv_image_laplacian(input, nx, ny, (double)dh, p->item[k].values) != 0)
                return mode2_fail("%s", denise_elastic_psv_image_conditioning_last_error());
        }
    }
    for (k = 0; k < p->count; ++k)
        if (!p->item[k].values) return mode2_fail("A-1 product %s was not computed", p->item[k].suffix);
    return 0;
}

static int a1_write_temps(const struct a1_products *p, size_t cells) {
    int k;
    for (k = 0; k < p->count; ++k)
        if (write_f64_file(p->item[k].temp_path, p->item[k].values, cells) != 0) return -1;
    return 0;
}

static int a1_publish(const struct a1_products *p) {
    int k;
    for (k = 0; k < p->count; ++k)
        if (rename(p->item[k].temp_path, p->item[k].final_path) != 0)
            return mode2_fail("A-1 cannot publish %s: %s", p->item[k].final_path, strerror(errno));
    return 0;
}

static void a1_report(const struct a1_products *p) {
    extern int RTM_ILLUM;
    int k;
    printf("  A-1 image conditioning products (FP64 row-major [y][x]):\n");
    if (RTM_ILLUM) printf("    illumination epsilon = %.17g (kappa * median W)\n", p->epsilon);
    for (k = 0; k < p->count; ++k) printf("    %s\n", p->item[k].final_path);
}

/* ---------------------------------------------------------------------
 * A-2 LSRTM outputs (records 154-159, docs/abb_a2_lsrtm.md).
 * Nothing below runs while all six records are zero.
 * ------------------------------------------------------------------- */
struct a2_outputs {
    int count;
    char (*final_path)[1024];
    char (*temp_path)[1024];
};

/* B4-W records 187-195 (docs/abb_b4w_window.md); they act inside A-2. */
static int b4w_enabled(void) {
    extern int RTM_WINDOW, LSRTM_CONTROL_STRIDE, RTM_QC_STRIDE;
    extern float RTM_OFFSET_MIN, RTM_OFFSET_MAX, RTM_OFFSET_TAPER;
    extern float RTM_SHIFT_SLOPE, RTM_SHIFT_KNEE, RTM_SHIFT_MAX;
    return RTM_WINDOW != 0 || LSRTM_CONTROL_STRIDE != 0 || RTM_QC_STRIDE != 0
        || RTM_OFFSET_MIN != 0.0f || RTM_OFFSET_MAX != 0.0f || RTM_OFFSET_TAPER != 0.0f
        || RTM_SHIFT_SLOPE != 0.0f || RTM_SHIFT_KNEE != 0.0f || RTM_SHIFT_MAX != 0.0f;
}

static int a2_enabled(void) {
    extern int LSRTM_ITER, RTM_DATA_RESIDUAL, LSRTM_PRECOND, RTM_TOPMUTE;
    extern float LSRTM_RECTAPER_RADIUS, LSRTM_RECTAPER_FLOOR, LSRTM_PRECOND_EPS;
    extern float RTM_TOPMUTE_THRESHOLD, RTM_TOPMUTE_SHIFT, RTM_TOPMUTE_TAPER;
    return LSRTM_ITER != 0 || RTM_DATA_RESIDUAL != 0 || LSRTM_PRECOND != 0
        || LSRTM_RECTAPER_RADIUS != 0.0f || LSRTM_RECTAPER_FLOOR != 0.0f
        || LSRTM_PRECOND_EPS != 0.0f || RTM_TOPMUTE != 0 || RTM_TOPMUTE_THRESHOLD != 0.0f
        || RTM_TOPMUTE_SHIFT != 0.0f || RTM_TOPMUTE_TAPER != 0.0f || b4w_enabled();
}

static int a2_validate(float dh) {
    extern int LSRTM_ITER, RTM_DATA_RESIDUAL, LSRTM_PRECOND;
    extern float LSRTM_RECTAPER_RADIUS, LSRTM_RECTAPER_FLOOR, LSRTM_PRECOND_EPS;
    if (LSRTM_ITER < 0 || LSRTM_ITER > 1000)
        return mode2_fail("A-2 LSRTM_ITER (record 154) must lie in 0..1000");
    if (RTM_DATA_RESIDUAL != 0 && RTM_DATA_RESIDUAL != 1)
        return mode2_fail("A-2 RTM_DATA_RESIDUAL (record 155) must be 0 or 1");
    if (LSRTM_PRECOND < 0 || LSRTM_PRECOND > 2)
        return mode2_fail("A-2 LSRTM_PRECOND (record 156) must be 0, 1 or 2");
    if (LSRTM_PRECOND != 0 && LSRTM_ITER == 0)
        return mode2_fail("A-2 LSRTM_PRECOND (record 156) needs LSRTM_ITER > 0");
    if (LSRTM_PRECOND != 0 && (!isfinite(LSRTM_PRECOND_EPS) || !(LSRTM_PRECOND_EPS > 0.0f)))
        return mode2_fail("A-2 LSRTM_PRECOND_EPS (record 159) must be finite and positive with LSRTM_PRECOND");
    if (LSRTM_PRECOND == 0 && LSRTM_PRECOND_EPS != 0.0f)
        return mode2_fail("A-2 LSRTM_PRECOND_EPS (record 159) must be 0 without LSRTM_PRECOND");
    if (LSRTM_RECTAPER_RADIUS != 0.0f
        && (!isfinite(LSRTM_RECTAPER_RADIUS) || !(LSRTM_RECTAPER_RADIUS >= dh) || LSRTM_ITER == 0))
        return mode2_fail("A-2 LSRTM_RECTAPER_RADIUS (record 157) must be 0 or >= DH, and needs LSRTM_ITER > 0");
    if (LSRTM_RECTAPER_RADIUS == 0.0f && LSRTM_RECTAPER_FLOOR != 0.0f)
        return mode2_fail("A-2 LSRTM_RECTAPER_FLOOR (record 158) must be 0 without a taper radius");
    if (!isfinite(LSRTM_RECTAPER_FLOOR) || LSRTM_RECTAPER_FLOOR < 0.0f || !(LSRTM_RECTAPER_FLOOR < 1.0f))
        return mode2_fail("A-2 LSRTM_RECTAPER_FLOOR (record 158) must lie in [0, 1)");
    {
        extern int RTM_TOPMUTE;
        extern float RTM_TOPMUTE_THRESHOLD, RTM_TOPMUTE_SHIFT, RTM_TOPMUTE_TAPER;
        if (RTM_TOPMUTE != 0 && RTM_TOPMUTE != 1)
            return mode2_fail("A-2 RTM_TOPMUTE (record 160) must be 0 or 1");
        if (RTM_TOPMUTE == 0 && (RTM_TOPMUTE_THRESHOLD != 0.0f || RTM_TOPMUTE_SHIFT != 0.0f || RTM_TOPMUTE_TAPER != 0.0f))
            return mode2_fail("A-2 records 161-163 must be 0 without RTM_TOPMUTE");
        if (RTM_TOPMUTE == 1 && (!isfinite(RTM_TOPMUTE_THRESHOLD) || !(RTM_TOPMUTE_THRESHOLD > 0.0f)
                                 || !(RTM_TOPMUTE_THRESHOLD < 1.0f)))
            return mode2_fail("A-2 RTM_TOPMUTE_THRESHOLD (record 161) must lie in (0, 1)");
        if (RTM_TOPMUTE == 1 && (!isfinite(RTM_TOPMUTE_SHIFT) || RTM_TOPMUTE_SHIFT < 0.0f))
            return mode2_fail("A-2 RTM_TOPMUTE_SHIFT (record 162) must be finite and >= 0");
        if (RTM_TOPMUTE == 1 && (!isfinite(RTM_TOPMUTE_TAPER) || RTM_TOPMUTE_TAPER < 0.0f))
            return mode2_fail("A-2 RTM_TOPMUTE_TAPER (record 163) must be finite and >= 0");
    }
    {
    extern int RTM_WINDOW, LSRTM_CONTROL_STRIDE, RTM_QC_STRIDE;
    extern float RTM_OFFSET_MIN, RTM_OFFSET_MAX, RTM_OFFSET_TAPER;
    extern float RTM_SHIFT_SLOPE, RTM_SHIFT_KNEE, RTM_SHIFT_MAX;
        extern int RTM_TOPMUTE;
        extern float RTM_TOPMUTE_SHIFT;
        if (RTM_WINDOW != 0 && RTM_WINDOW != 1)
            return mode2_fail("B4-W RTM_WINDOW (record 187) must be 0 or 1");
        if (RTM_WINDOW == 1 && RTM_TOPMUTE != 1)
            return mode2_fail("B4-W RTM_WINDOW (record 187) needs RTM_TOPMUTE (record 160) = 1");
        if (RTM_WINDOW == 0 && (RTM_OFFSET_MIN != 0.0f || RTM_OFFSET_MAX != 0.0f || RTM_OFFSET_TAPER != 0.0f
                                || RTM_SHIFT_SLOPE != 0.0f || RTM_SHIFT_KNEE != 0.0f || RTM_SHIFT_MAX != 0.0f))
            return mode2_fail("B4-W records 188-193 must be 0 without RTM_WINDOW");
        if (!isfinite(RTM_OFFSET_MIN) || RTM_OFFSET_MIN < 0.0f)
            return mode2_fail("B4-W RTM_OFFSET_MIN (record 188) must be finite and >= 0");
        if (!isfinite(RTM_OFFSET_MAX) || (RTM_OFFSET_MAX != 0.0f && !(RTM_OFFSET_MAX > RTM_OFFSET_MIN)))
            return mode2_fail("B4-W RTM_OFFSET_MAX (record 189) must be 0 (no limit) or > RTM_OFFSET_MIN");
        if (!isfinite(RTM_OFFSET_TAPER) || RTM_OFFSET_TAPER < 0.0f)
            return mode2_fail("B4-W RTM_OFFSET_TAPER (record 190) must be finite and >= 0");
        if (!isfinite(RTM_SHIFT_SLOPE) || RTM_SHIFT_SLOPE < 0.0f)
            return mode2_fail("B4-W RTM_SHIFT_SLOPE (record 191) must be finite and >= 0");
        if (!isfinite(RTM_SHIFT_KNEE) || RTM_SHIFT_KNEE < 0.0f)
            return mode2_fail("B4-W RTM_SHIFT_KNEE (record 192) must be finite and >= 0");
        if (!isfinite(RTM_SHIFT_MAX) || (RTM_SHIFT_MAX != 0.0f && !(RTM_SHIFT_MAX >= RTM_TOPMUTE_SHIFT)))
            return mode2_fail("B4-W RTM_SHIFT_MAX (record 193) must be 0 (no cap) or >= RTM_TOPMUTE_SHIFT");
        if (LSRTM_CONTROL_STRIDE != 0 && (LSRTM_CONTROL_STRIDE < 2 || LSRTM_ITER == 0))
            return mode2_fail("B4-W LSRTM_CONTROL_STRIDE (record 194) must be 0 or >= 2, and needs LSRTM_ITER > 0");
        if (RTM_QC_STRIDE < 0 || (RTM_QC_STRIDE != 0 && LSRTM_ITER == 0))
            return mode2_fail("B4-W RTM_QC_STRIDE (record 195) must be 0 or >= 1, and needs LSRTM_ITER > 0");
    }
    return 0;
}

static void a2_release(struct a2_outputs *o) {
    free(o->final_path); free(o->temp_path);
    memset(o, 0, sizeof(*o));
}

/* Files: lsrtm_lambda, lsrtm_mu, lsrtm_{lambda,mu}.iter_k (k = 1..N), lsrtm_misfit.txt. */
static int a2_plan(struct a2_outputs *o, const char *prefix) {
    extern int LSRTM_ITER;
    int k, n = 0;
    memset(o, 0, sizeof(*o));
    if (LSRTM_ITER == 0) return 0;
    o->count = 3 + 2 * LSRTM_ITER;
    o->final_path = calloc((size_t)o->count, sizeof(*o->final_path));
    o->temp_path = calloc((size_t)o->count, sizeof(*o->temp_path));
    if (!o->final_path || !o->temp_path) { a2_release(o); return mode2_fail("A-2 cannot allocate output names"); }
    for (k = 0; k < o->count; ++k) {
        char name[64], format[96];
        if (k == 0) snprintf(name, sizeof(name), "lsrtm_lambda.bin");
        else if (k == 1) snprintf(name, sizeof(name), "lsrtm_mu.bin");
        else if (k == o->count - 1) snprintf(name, sizeof(name), "lsrtm_misfit.txt");
        else snprintf(name, sizeof(name), "lsrtm_%s.iter_%d.bin", (k - 2) % 2 ? "mu" : "lambda", (k - 2) / 2 + 1);
        snprintf(format, sizeof(format), "%%s.%s", name);
        if (make_path(o->final_path[n], sizeof(o->final_path[n]), format, prefix, 0) != 0) { a2_release(o); return -1; }
        snprintf(format, sizeof(format), "%%s.%s.tmp", name);
        if (make_path(o->temp_path[n], sizeof(o->temp_path[n]), format, prefix, 0) != 0) { a2_release(o); return -1; }
        ++n;
    }
    return 0;
}

static void a2_remove(const struct a2_outputs *o) {
    int k;
    for (k = 0; k < o->count; ++k) { remove(o->temp_path[k]); remove(o->final_path[k]); }
}

static void a2_stats(const double *w, size_t cells, double *mn, double *median, double *mx) {
    size_t p;
    *mn = *mx = w[0];
    for (p = 1; p < cells; ++p) { if (w[p] < *mn) *mn = w[p]; if (w[p] > *mx) *mx = w[p]; }
    if (denise_elastic_psv_illumination_epsilon(w, cells, 1.0, median) != 0) *median = 0.0;
}

/* Global arrays on the writing rank; iterates hold done * cells values. */
static int a2_write_temps(const struct a2_outputs *o, const struct denise_elastic_psv_lsrtm_result *r,
                          const double *it_lambda, const double *it_mu,
                          const double *w, const double *wl, const double *wm, size_t cells) {
    extern int LSRTM_ITER, RTM_DATA_RESIDUAL, LSRTM_PRECOND;
    extern float LSRTM_RECTAPER_RADIUS, LSRTM_RECTAPER_FLOOR, LSRTM_PRECOND_EPS;
    int k, done = r->iterations_done;
    FILE *text;
    if (!o->count) return 0;
    if (done != LSRTM_ITER) return mode2_fail("A-2 LSRTM ended after %d of %d iterations", done, LSRTM_ITER);
    if (write_f64_file(o->temp_path[0], it_lambda + (size_t)(done - 1) * cells, cells) != 0
        || write_f64_file(o->temp_path[1], it_mu + (size_t)(done - 1) * cells, cells) != 0) return -1;
    for (k = 0; k < done; ++k)
        if (write_f64_file(o->temp_path[2 + 2 * k], it_lambda + (size_t)k * cells, cells) != 0
            || write_f64_file(o->temp_path[3 + 2 * k], it_mu + (size_t)k * cells, cells) != 0) return -1;
    text = fopen(o->temp_path[o->count - 1], "w");
    if (!text) return mode2_fail("A-2 cannot create %s: %s", o->temp_path[o->count - 1], strerror(errno));
    fprintf(text, "# A-2 LSRTM (CGLS), docs/abb_a2_lsrtm.md\n");
    fprintf(text, "# program revision %s\n", denise_revision());
    fprintf(text, "# LSRTM_ITER %d RTM_DATA_RESIDUAL %d LSRTM_PRECOND %d LSRTM_PRECOND_EPS %.9g\n",
            LSRTM_ITER, RTM_DATA_RESIDUAL, LSRTM_PRECOND, (double)LSRTM_PRECOND_EPS);
    fprintf(text, "# LSRTM_RECTAPER_RADIUS %.9g LSRTM_RECTAPER_FLOOR %.9g\n",
            (double)LSRTM_RECTAPER_RADIUS, (double)LSRTM_RECTAPER_FLOOR);
    {
        extern int RTM_TOPMUTE;
        extern float RTM_TOPMUTE_THRESHOLD, RTM_TOPMUTE_SHIFT, RTM_TOPMUTE_TAPER;
        fprintf(text, "# RTM_TOPMUTE %d THRESHOLD %.9g SHIFT %.9g TAPER %.9g\n", RTM_TOPMUTE,
                (double)RTM_TOPMUTE_THRESHOLD, (double)RTM_TOPMUTE_SHIFT, (double)RTM_TOPMUTE_TAPER);
    }
    if (b4w_enabled()) {
        extern int RTM_WINDOW, LSRTM_CONTROL_STRIDE, RTM_QC_STRIDE;
        extern float RTM_OFFSET_MIN, RTM_OFFSET_MAX, RTM_OFFSET_TAPER;
        extern float RTM_SHIFT_SLOPE, RTM_SHIFT_KNEE, RTM_SHIFT_MAX;
        fprintf(text, "# RTM_WINDOW %d OFFSET_MIN %.9g OFFSET_MAX %.9g OFFSET_TAPER %.9g SHIFT_SLOPE %.9g "
                      "SHIFT_KNEE %.9g SHIFT_MAX %.9g LSRTM_CONTROL_STRIDE %d RTM_QC_STRIDE %d\n",
                RTM_WINDOW, (double)RTM_OFFSET_MIN, (double)RTM_OFFSET_MAX, (double)RTM_OFFSET_TAPER,
                (double)RTM_SHIFT_SLOPE, (double)RTM_SHIFT_KNEE, (double)RTM_SHIFT_MAX,
                LSRTM_CONTROL_STRIDE, RTM_QC_STRIDE);
    }
    if (w) {
        double a, b, c;
        a2_stats(w, cells, &a, &b, &c);
        fprintf(text, "# W common min %.17g median %.17g max %.17g eps %.17g\n", a, b, c, r->eps_common);
    }
    if (wl && wm) {
        double a, b, c;
        a2_stats(wl, cells, &a, &b, &c);
        fprintf(text, "# W lambda min %.17g median %.17g max %.17g eps %.17g\n", a, b, c, r->eps_lambda);
        a2_stats(wm, cells, &a, &b, &c);
        fprintf(text, "# W mu min %.17g median %.17g max %.17g eps %.17g\n", a, b, c, r->eps_mu);
    }
    fprintf(text, "# iteration half_squared_residual adjoint_relative\n");
    fprintf(text, "0 %.17g -\n", r->misfit[0]);
    for (k = 0; k < done; ++k)
        fprintf(text, "%d %.17g %.6e\n", k + 1, r->misfit[k + 1], r->adjoint_relative[k]);
    fprintf(text, "# true half_squared_residual after the last iteration %.17g\n", r->true_misfit);
    if (r->control_misfit) {
        fprintf(text, "# B4-W control shots (held out): %d\n", r->control_shots);
        fprintf(text, "# iteration control_half_squared_residual\n");
        for (k = 0; k <= done; ++k) fprintf(text, "c%d %.17g\n", k, r->control_misfit[k]);
        fprintf(text, "# control true half_squared_residual after the last iteration %.17g\n", r->control_true_misfit);
    }
    if (fclose(text) != 0) return mode2_fail("A-2 close failed for %s", o->temp_path[o->count - 1]);
    return 0;
}

static int a2_publish(const struct a2_outputs *o) {
    int k;
    for (k = 0; k < o->count; ++k)
        if (rename(o->temp_path[k], o->final_path[k]) != 0)
            return mode2_fail("A-2 cannot publish %s: %s", o->final_path[k], strerror(errno));
    return 0;
}

static void a2_report(const struct a2_outputs *o, const struct denise_elastic_psv_lsrtm_result *r) {
    int k;
    printf("  A-2 LSRTM: %d CGLS iterations; 1/2||r||^2:", r->iterations_done);
    if (r->misfit) for (k = 0; k <= r->iterations_done; ++k) printf(" %.6e", r->misfit[k]);
    printf("\n  A-2 true 1/2||d - J dm||^2 after the last iteration: %.6e\n", r->true_misfit);
    if (r->control_misfit) {
        printf("  B4-W %d control shots, 1/2||r||^2:", r->control_shots);
        for (k = 0; k <= r->iterations_done; ++k) printf(" %.6e", r->control_misfit[k]);
        printf("\n  B4-W control true 1/2||r||^2 after the last iteration: %.6e\n", r->control_true_misfit);
    }
    if (r->qc_count) printf("  B4-W QC gathers written for %d shots (*.lsrtm_qc.shot_<n>.*.bin)\n", r->qc_count);
    for (k = 0; k < o->count; ++k) printf("    %s\n", o->final_path[k]);
}

/* B4-W QC gathers (record 195): for one shot (1-based number) write the
 * weight W, F(m0) and J dm of the final image from packed [t][r][vx,vy]
 * global traces as float32 [t][r] files:
 *   <prefix>.lsrtm_qc.shot_<n>.weight.bin (W, equal for vx and vy),
 *   <prefix>.lsrtm_qc.shot_<n>.background.{vx,vy}.bin,
 *   <prefix>.lsrtm_qc.shot_<n>.born.{vx,vy}.bin. */
static int b4w_write_qc(const char *prefix, int shot, int nt, int nrec,
                        const float *weight, const float *background, const float *born) {
    static const char *const names[5] = {"weight", "background.vx", "background.vy", "born.vx", "born.vy"};
    const float *packed[5];
    float *trace = malloc((size_t)nt * (size_t)(nrec ? nrec : 1) * sizeof(float));
    int f, t, r;
    packed[0] = weight; packed[1] = background; packed[2] = background; packed[3] = born; packed[4] = born;
    if (!trace) return mode2_fail("B4-W cannot allocate a QC gather");
    for (f = 0; f < 5; ++f) {
        char path[1024], format[96];
        FILE *stream;
        int c = (f == 2 || f == 4) ? 1 : 0;
        size_t count = (size_t)nt * (size_t)nrec;
        for (t = 0; t < nt; ++t)
            for (r = 0; r < nrec; ++r)
                trace[(size_t)t * nrec + r] = packed[f][((size_t)t * nrec + r) * 2 + c];
        snprintf(format, sizeof(format), "%%s.lsrtm_qc.shot_%%d.%s.bin", names[f]);
        if (make_path(path, sizeof(path), format, prefix, shot) != 0) { free(trace); return -1; }
        stream = fopen(path, "wb");
        if (!stream) { free(trace); return mode2_fail("B4-W cannot create %s: %s", path, strerror(errno)); }
        if (count && fwrite(trace, sizeof(float), count, stream) != count) {
            fclose(stream); free(trace); return mode2_fail("B4-W short write to %s", path);
        }
        if (fclose(stream) != 0) { free(trace); return mode2_fail("B4-W close failed for %s", path); }
    }
    free(trace);
    return 0;
}

static int a2_options(struct denise_elastic_psv_lsrtm_options *opt, const float *mu_local,
                      const double *taper_local) {
    extern int LSRTM_ITER, RTM_DATA_RESIDUAL, LSRTM_PRECOND, RTM_ILLUM;
    extern float LSRTM_PRECOND_EPS;
    memset(opt, 0, sizeof(*opt));
    opt->iterations = LSRTM_ITER;
    opt->data_residual = RTM_DATA_RESIDUAL;
    opt->precondition = LSRTM_PRECOND;
    opt->kappa = (double)LSRTM_PRECOND_EPS;
    opt->taper = taper_local;
    opt->mu = mu_local;
    opt->want_common_map = RTM_ILLUM;
    {
        extern int RTM_TOPMUTE, NT;
        extern float RTM_TOPMUTE_THRESHOLD, RTM_TOPMUTE_SHIFT, RTM_TOPMUTE_TAPER, DT;
        opt->topmute = RTM_TOPMUTE;
        opt->mute_threshold = (double)RTM_TOPMUTE_THRESHOLD;
        opt->mute_shift = (double)RTM_TOPMUTE_SHIFT;
        opt->mute_taper = (double)RTM_TOPMUTE_TAPER;
        opt->nt = NT;
        opt->dt = (double)DT;
    }
    {
    extern int RTM_WINDOW, LSRTM_CONTROL_STRIDE, RTM_QC_STRIDE;
    extern float RTM_OFFSET_MIN, RTM_OFFSET_MAX, RTM_OFFSET_TAPER;
    extern float RTM_SHIFT_SLOPE, RTM_SHIFT_KNEE, RTM_SHIFT_MAX;
        opt->window = RTM_WINDOW;
        opt->offset_min = (double)RTM_OFFSET_MIN;
        opt->offset_max = (double)RTM_OFFSET_MAX;
        opt->offset_taper = (double)RTM_OFFSET_TAPER;
        opt->shift_slope = (double)RTM_SHIFT_SLOPE;
        opt->shift_knee = (double)RTM_SHIFT_KNEE;
        opt->shift_max = (double)RTM_SHIFT_MAX;
        opt->control_stride = LSRTM_CONTROL_STRIDE;
        opt->qc_stride = RTM_QC_STRIDE;
    }
    return 0;
}

/* ---------------------------------------------------------------------
 * A-3 RFWI (records 164-168, docs/abb_a3_rfwi.md), serial CPU only.
 * Nothing below runs while all five records are zero.
 * ------------------------------------------------------------------- */
static int a3_enabled(void) {
    extern int RFWI_ITER, RFWI_PARAM, RFWI_CGLS;
    extern float RFWI_SMOOTH, RFWI_STEP;
    return RFWI_ITER != 0 || RFWI_SMOOTH != 0.0f || RFWI_PARAM != 0
        || RFWI_STEP != 0.0f || RFWI_CGLS != 0;
}

static int a3_validate(void) {
    extern int RFWI_ITER, RFWI_PARAM, RFWI_CGLS, LSRTM_ITER, RTM_DATA_RESIDUAL, FREE_SURF;
    extern float RFWI_SMOOTH, RFWI_STEP;
    if (RFWI_ITER < 1 || RFWI_ITER > 1000)
        return mode2_fail("A-3 RFWI_ITER (record 164) must lie in 1..1000 when records 164-168 are set");
    if (!isfinite(RFWI_SMOOTH) || !(RFWI_SMOOTH > 0.0f))
        return mode2_fail("A-3 RFWI_SMOOTH (record 165) must be finite and positive");
    if (RFWI_PARAM < 0 || RFWI_PARAM > 2)
        return mode2_fail("A-3 RFWI_PARAM (record 166) must be 0, 1 or 2");
    if (!isfinite(RFWI_STEP) || !(RFWI_STEP > 0.0f) || RFWI_STEP > 0.2f)
        return mode2_fail("A-3 RFWI_STEP (record 167) must lie in (0, 0.2]");
    if (RFWI_CGLS < 1 || RFWI_CGLS > 1000)
        return mode2_fail("A-3 RFWI_CGLS (record 168) must lie in 1..1000");
    if (LSRTM_ITER < 1)
        return mode2_fail("A-3 needs LSRTM_ITER (record 154) >= 1 for the initial image");
    if (RTM_DATA_RESIDUAL != 1)
        return mode2_fail("A-3 needs RTM_DATA_RESIDUAL (record 155) = 1 (d_R = d - F(m_start))");
    if (a1_enabled())
        return mode2_fail("A-3 does not combine with the A-1 records 150-153");
    if (FREE_SURF != 0)
        return mode2_fail("A-3 v1 does not support FREE_SURF");
    return 0;
}

struct a3_outputs {
    const char *prefix;
    FILE *log;
    size_t cells;
    int cycles_planned;
    char log_temp[1024], log_final[1024], log_failed[1024];
};

static const char *const a3_final_names[] = {
    "vp", "vs"
};
/* rfwi_lambda/mu.iter_N hold the image b = M y (interface Revision 2). */
static const char *const a3_cycle_names[] = {
    "vp", "vs", "lambda", "mu", "grad_z", "gterm_as1", "gterm_ats0", "gterm_h"
};
#define A3_FINALS ((int)(sizeof(a3_final_names) / sizeof(a3_final_names[0])))
#define A3_CYCLE_FILES ((int)(sizeof(a3_cycle_names) / sizeof(a3_cycle_names[0])))

/* kind 0: final, 1: final temporary, 2: cycle file of cycle k */
static int a3_path(char *path, size_t capacity, const char *prefix, const char *name, int kind, int k) {
    char format[128];
    if (kind == 2) snprintf(format, sizeof(format), "%%s.rfwi_%s.iter_%d.bin", name, k);
    else snprintf(format, sizeof(format), "%%s.rfwi_%s.bin%s", name, kind ? ".tmp" : "");
    return make_path(path, capacity, format, prefix, 0);
}

static int a3_remove_all(const struct a3_outputs *o) {
    char path[1024];
    int f, k;
    for (f = 0; f < A3_FINALS; ++f) {
        if (a3_path(path, sizeof(path), o->prefix, a3_final_names[f], 0, 0) != 0) return -1;
        remove(path);
        if (a3_path(path, sizeof(path), o->prefix, a3_final_names[f], 1, 0) != 0) return -1;
        remove(path);
    }
    for (k = 1; k <= o->cycles_planned; ++k)
        for (f = 0; f < A3_CYCLE_FILES; ++f) {
            if (a3_path(path, sizeof(path), o->prefix, a3_cycle_names[f], 2, k) != 0) return -1;
            remove(path);
        }
    remove(o->log_temp); remove(o->log_final); remove(o->log_failed);
    return 0;
}

/* One file set per cycle; the final set (temporary until the run succeeds)
 * always holds the last completed cycle. */
static int a3_cycle(void *user, const struct denise_elastic_psv_rfwi_cycle *c) {
    struct a3_outputs *o = (struct a3_outputs *)user;
    size_t n = o->cells, np = (size_t)c->params * n;
    char path[1024];
    int pass;
    for (pass = 0; pass < 2; ++pass) {
        int kind = pass ? 1 : 2;
        if (a3_path(path, sizeof(path), o->prefix, "vp", kind, c->cycle) != 0 || write_f64_file(path, c->vp, n) != 0
            || a3_path(path, sizeof(path), o->prefix, "vs", kind, c->cycle) != 0 || write_f64_file(path, c->vs, n) != 0)
            return -1;
    }
    if (a3_path(path, sizeof(path), o->prefix, "lambda", 2, c->cycle) != 0 || write_f64_file(path, c->image_lambda, n) != 0
        || a3_path(path, sizeof(path), o->prefix, "mu", 2, c->cycle) != 0 || write_f64_file(path, c->image_mu, n) != 0
        || a3_path(path, sizeof(path), o->prefix, "grad_z", 2, c->cycle) != 0 || write_f64_file(path, c->grad_z, np) != 0
        || a3_path(path, sizeof(path), o->prefix, "gterm_as1", 2, c->cycle) != 0 || write_f64_file(path, c->term_as1, np) != 0
        || a3_path(path, sizeof(path), o->prefix, "gterm_ats0", 2, c->cycle) != 0 || write_f64_file(path, c->term_ats0, np) != 0
        || a3_path(path, sizeof(path), o->prefix, "gterm_h", 2, c->cycle) != 0 || write_f64_file(path, c->term_h, np) != 0)
        return -1;
    fprintf(o->log, "%d %.17g %.17g %d %d %.9e %.9e %.9e %.9e %.9e %.17g %d %.9e %d %.17g %d %.17g %d\n",
            c->cycle, c->e_a0, c->e_a1, c->image_accepted, c->n_eff, c->rho,
            c->norm_as1, c->norm_ats0, c->norm_h, c->norm_gz, c->alpha, c->trials, c->max_dv,
            c->background_accepted, c->e_c, c->check_passed, c->e_d, c->accepted_total);
    if (fflush(o->log) != 0) return mode2_fail("A-3 cannot write %s", o->log_temp);
    printf("  A-3 cycle %d: E image %.6e -> %.6e (%s), step alpha %.4e max dV/V %.4e after %d trial(s) (%s),"
           " E %.6e, check %s E %.6e, rho %.4e\n",
           c->cycle, c->e_a0, c->e_a1, c->image_accepted ? "kept" : "not kept", c->alpha, c->max_dv,
           c->trials, c->background_accepted ? "accepted" : "none", c->e_c,
           !c->background_accepted ? "not run" : c->check_passed ? "passed" : "failed", c->e_d, c->rho);
    fflush(stdout);
    return 0;
}

static int a3_run(const struct denise_elastic_psv_migration_request *request,
                  const struct denise_elastic_psv_lsrtm_options *lsrtm,
                  const float *lambda, const float *mu, const float *rho, size_t cells,
                  const char *prefix) {
    extern int NX, NY, RFWI_ITER, RFWI_PARAM, RFWI_CGLS, LSRTM_ITER, RTM_DATA_RESIDUAL;
    extern int LSRTM_PRECOND, RTM_TOPMUTE;
    extern float RFWI_SMOOTH, RFWI_STEP, DH, DT, LSRTM_PRECOND_EPS;
    extern float LSRTM_RECTAPER_RADIUS, LSRTM_RECTAPER_FLOOR;
    extern float RTM_TOPMUTE_THRESHOLD, RTM_TOPMUTE_SHIFT, RTM_TOPMUTE_TAPER;
    static const char *const stops[] = { "-", "cycle count reached", "no admissible step after 5 trials",
                                         "two failed image checks in a row" };
    struct denise_elastic_psv_rfwi_options options;
    struct denise_elastic_psv_rfwi_result res;
    struct a3_outputs o;
    char from[1024], to[1024];
    int f, status;

    memset(&o, 0, sizeof(o));
    memset(&res, 0, sizeof(res));
    o.prefix = prefix; o.cells = cells; o.cycles_planned = RFWI_ITER;
    if (make_path(o.log_temp, sizeof(o.log_temp), "%s.rfwi_cycles.txt.tmp", prefix, 0) != 0
        || make_path(o.log_final, sizeof(o.log_final), "%s.rfwi_cycles.txt", prefix, 0) != 0
        || make_path(o.log_failed, sizeof(o.log_failed), "%s.rfwi_cycles.failed.txt", prefix, 0) != 0
        || a3_remove_all(&o) != 0)
        return -1;
    o.log = fopen(o.log_temp, "w");
    if (!o.log) return mode2_fail("A-3 cannot create %s: %s", o.log_temp, strerror(errno));
    fprintf(o.log, "# A-3 RFWI v1 (form B, alternating), docs/abb_a3_rfwi.md\n");
    fprintf(o.log, "# program revision %s\n", denise_revision());
    fprintf(o.log, "# RFWI_ITER %d RFWI_SMOOTH %.9g RFWI_PARAM %d RFWI_STEP %.9g RFWI_CGLS %d\n",
            RFWI_ITER, (double)RFWI_SMOOTH, RFWI_PARAM, (double)RFWI_STEP, RFWI_CGLS);
    fprintf(o.log, "# LSRTM_ITER %d RTM_DATA_RESIDUAL %d LSRTM_PRECOND %d LSRTM_PRECOND_EPS %.9g\n",
            LSRTM_ITER, RTM_DATA_RESIDUAL, LSRTM_PRECOND, (double)LSRTM_PRECOND_EPS);
    fprintf(o.log, "# LSRTM_RECTAPER_RADIUS %.9g LSRTM_RECTAPER_FLOOR %.9g\n",
            (double)LSRTM_RECTAPER_RADIUS, (double)LSRTM_RECTAPER_FLOOR);
    fprintf(o.log, "# RTM_TOPMUTE %d THRESHOLD %.9g SHIFT %.9g TAPER %.9g\n", RTM_TOPMUTE,
            (double)RTM_TOPMUTE_THRESHOLD, (double)RTM_TOPMUTE_SHIFT, (double)RTM_TOPMUTE_TAPER);
    fprintf(o.log, "# cycle E_a0 E_a1 image_accepted n_eff rho |as1| |ats0| |h| |g_z| alpha trials max_dV/V"
                   " background_accepted E_c check_passed E_d accepted_total\n");
    fflush(o.log);

    memset(&options, 0, sizeof(options));
    options.lsrtm = *lsrtm;
    options.cycles = RFWI_ITER;
    options.sigma = (double)RFWI_SMOOTH;
    options.mode = RFWI_PARAM;
    options.step = (double)RFWI_STEP;
    options.cgls_steps = RFWI_CGLS;
    options.nx = NX; options.ny = NY;
    options.dh = (double)DH; options.dt = (double)DT;
    options.lambda0 = lambda; options.mu0 = mu; options.rho = rho;
    printf("\nA-3 RFWI: %d cycle(s), sigma %.9g m, mode %d, first step %.9g, %d CGLS step(s) per cycle\n",
           RFWI_ITER, (double)RFWI_SMOOTH, RFWI_PARAM, (double)RFWI_STEP, RFWI_CGLS);
    fflush(stdout);
    status = denise_elastic_psv_rfwi_serial(request, &options, a3_cycle, &o, &res);
    if (status == 0 && res.cycles_done < 1) status = mode2_fail("A-3 completed no cycle");
    else if (status != 0) mode2_fail("A-3 RFWI failed after %d cycle(s): %s", res.cycles_done,
                                     denise_elastic_psv_rfwi_last_error());
    fprintf(o.log, "# E_initial %.17g s0_norm %.17g cycles_done %d stop %d (%s)%s\n",
            res.e_initial, res.s0_norm, res.cycles_done, res.stop_reason,
            stops[res.stop_reason >= 1 && res.stop_reason <= 3 ? res.stop_reason : 0],
            status ? " FAILED" : "");
    if (fclose(o.log) != 0 && status == 0) status = mode2_fail("A-3 close failed for %s", o.log_temp);
    if (status != 0) {
        for (f = 0; f < A3_FINALS; ++f)
            if (a3_path(from, sizeof(from), prefix, a3_final_names[f], 1, 0) == 0) remove(from);
        rename(o.log_temp, o.log_failed);
        return -1;
    }
    for (f = 0; f < A3_FINALS; ++f) {
        if (a3_path(from, sizeof(from), prefix, a3_final_names[f], 1, 0) != 0
            || a3_path(to, sizeof(to), prefix, a3_final_names[f], 0, 0) != 0) return -1;
        if (rename(from, to) != 0) return mode2_fail("A-3 cannot publish %s: %s", to, strerror(errno));
    }
    if (rename(o.log_temp, o.log_final) != 0)
        return mode2_fail("A-3 cannot publish %s: %s", o.log_final, strerror(errno));
    printf("\nM9 elastic P/SV MODE=2 with A-3 RFWI complete: %d cycle(s), stop: %s\n"
           "  E initial %.9e; cycle log %s\n",
           res.cycles_done, stops[res.stop_reason >= 1 && res.stop_reason <= 3 ? res.stop_reason : 0],
           res.e_initial, o.log_final);
    return 0;
}

static void free_inputs(struct mode2_source *sources, int shot_count,
                        struct denise_elastic_psv_migration_shot *shots,
                        float *lambda, float *mu, float *rho,
                        int *receiver_i, int *receiver_j) {
    int shot;
    if (sources)
        for (shot = 0; shot < shot_count; ++shot) free(sources[shot].samples);
    if (shots)
        for (shot = 0; shot < shot_count; ++shot) free((void *)shots[shot].migration_data);
    free(sources); free(shots);
    free(lambda); free(mu); free(rho);
    free(receiver_i); free(receiver_j);
}

int denise_elastic_psv_migration_mode2(void) {
    extern int NX, NY, NT, NSHOTS, L, INVMAT1, FDORDER, NDT, DTINV;
    extern int FREE_SURF, BOUNDARY, NP, NPROCX, NPROCY, READMOD, READREC;
    extern int SRCREC, RUN_MULTIPLE_SHOTS, SEISMO, INV_STF, FW, MYID, QUELLART;
    extern float DH, TIME, DT, DAMPING, FPML, npower, k_max_PML, REFREC[4];
    extern char MFILE[STRING_SIZE], SOURCE_FILE[STRING_SIZE], REC_FILE[STRING_SIZE];
    extern char MIGRATION_SOURCE_PREFIX[STRING_SIZE2];
    extern char MIGRATION_DATA_PREFIX[STRING_SIZE2];
    extern char MIGRATION_IMAGE_PREFIX[STRING_SIZE2];
    extern FILE *FP;
    extern int RTM_ILLUM;
    extern float LSRTM_RECTAPER_RADIUS, LSRTM_RECTAPER_FLOOR;

    struct denise_elastic_psv_migration_request request;
    struct denise_elastic_psv_migration_result result;
    struct denise_elastic_psv_migration_shot *shots = NULL;
    struct mode2_source *sources = NULL;
    float *lambda = NULL, *mu = NULL, *rho = NULL;
    int *receiver_i = NULL, *receiver_j = NULL;
    int receiver_count = 0, shot;
    size_t cells, data_samples;
    float vmax = 0.0f;
    char path[1024], lambda_final[1024], mu_final[1024];
    char lambda_temp[1024], mu_temp[1024];
    int lambda_published = 0;
    struct a1_products a1;
    int a1_on = a1_enabled();
    double *illumination = NULL;
    struct a2_outputs a2;
    struct denise_elastic_psv_lsrtm_result lres;
    int a2_on = a2_enabled();
    int a3_on = a3_enabled();
    double *taper = NULL;

    mode2_error[0] = '\0';
    memset(&request, 0, sizeof(request));
    memset(&result, 0, sizeof(result));
    memset(&a1, 0, sizeof(a1));
    memset(&a2, 0, sizeof(a2));
    memset(&lres, 0, sizeof(lres));
    lambda_final[0] = mu_final[0] = lambda_temp[0] = mu_temp[0] = '\0';

    if (a3_on) {
        /* Every rank reads the same records and stops here before any I/O. */
#ifdef DENISE_ENABLE_CUDA_M9_MODE2
        return mode2_fail("A-3 RFWI (records 164-168) v1 runs on the CPU only, not in the CUDA build");
#endif
        if (NP != 1 || NPROCX != 1 || NPROCY != 1)
            return mode2_fail("A-3 RFWI (records 164-168) v1 is serial: one MPI rank, NPROCX=NPROCY=1");
    }

#ifdef DENISE_ENABLE_CUDA_M9_MODE2
    if (NP != 1 || NPROCX != 1 || NPROCY != 1)
        return mode2_fail("CUDA-M9e-4 unsupported envelope: exactly one MPI rank and NPROCX=NPROCY=1 required");
    fprintf(stdout,"M9 MODE=2 backend: CUDA-M9e-4 (no CPU fallback)\n");
#else
    if (NP != 1 || NPROCX != 1 || NPROCY != 1) return denise_elastic_psv_migration_mode2_mpi();
    fprintf(stdout,"M9 MODE=2 backend: CPU-M9\n");
#endif
    if (MYID != 0 || NP != 1 || NPROCX != 1 || NPROCY != 1)
        return mode2_fail("M9c MODE=2 requires one MPI rank and NPROCX=NPROCY=1");
    if (make_path(lambda_final, sizeof(lambda_final), "%s.image_lambda_raw.bin",
                  MIGRATION_IMAGE_PREFIX, 0) != 0
        || make_path(mu_final, sizeof(mu_final), "%s.image_mu_raw.bin",
                     MIGRATION_IMAGE_PREFIX, 0) != 0
        || make_path(lambda_temp, sizeof(lambda_temp), "%s.image_lambda_raw.bin.tmp",
                     MIGRATION_IMAGE_PREFIX, 0) != 0
        || make_path(mu_temp, sizeof(mu_temp), "%s.image_mu_raw.bin.tmp",
                     MIGRATION_IMAGE_PREFIX, 0) != 0)
        return -1;

    /* A failed run must not leave either member of a successful-looking pair. */
    remove(lambda_temp); remove(mu_temp); remove(lambda_final); remove(mu_final);
    if (a1_on) {
        if (a1_validate() != 0 || a1_plan(&a1, MIGRATION_IMAGE_PREFIX) != 0) return -1;
        a1_remove(&a1);
    }
    if (a3_on) {
        /* A-3 publishes its own rfwi_* files instead of the A-2 lsrtm_* set. */
        if (a2_validate(DH) != 0 || a3_validate() != 0) return -1;
    } else if (a2_on) {
        if (a2_validate(DH) != 0 || a2_plan(&a2, MIGRATION_IMAGE_PREFIX) != 0) return -1;
        a2_remove(&a2);
    }

    if (L != 0) return mode2_fail("M9c MODE=2 requires L=0 (got %d)", L);
    if (INVMAT1 != 3)
        return mode2_fail("M9c MODE=2 requires INVMAT1=3 lambda/mu/rho semantics");
    if (FDORDER != 4)
        return mode2_fail("M9c MODE=2 requires FDORDER=4 (got %d)", FDORDER);
    if (NDT != 1 || DTINV != 1)
        return mode2_fail("M9c MODE=2 requires NDT=DTINV=1");
    if (FREE_SURF != 0 && FREE_SURF != 1) return mode2_fail("M9 MODE=2 FREE_SURF must be 0 or 1");
    if (BOUNDARY != 0) return mode2_fail("M9c MODE=2 does not support BOUNDARY");
    if (INV_STF != 0)
        return mode2_fail("M9c MODE=2 requires INV_STF=0 and prepared source samples");
    if (!READMOD) return mode2_fail("M9c MODE=2 requires READMOD=1");
    if (SRCREC != 1 || RUN_MULTIPLE_SHOTS != 1)
        return mode2_fail("M9c MODE=2 requires SRCREC=1 and RUN_MULTIPLE_SHOTS=1");
    if (READREC != 1)
        return mode2_fail("M9c MODE=2 requires fixed receiver geometry READREC=1");
    if (SEISMO != 1)
        return mode2_fail("M9c MODE=2 requires SEISMO=1 direct vx/vy components");
    if (QUELLART != 3)
        return mode2_fail("M9c MODE=2 requires QUELLART=3 prepared source samples");
    if (NSHOTS < 1) return mode2_fail("M9c MODE=2 requires at least one shot");
    if (!(TIME > 0.0f) || !(DT > 0.0f))
        return mode2_fail("M9c MODE=2 requires positive TIME and DT");
    NT = iround(TIME / DT);
    if (NT < 1) return mode2_fail("M9c MODE=2 TIME/DT yields no timesteps");
    if (checked_product((size_t)NX, (size_t)NY, &cells) != 0)
        return mode2_fail("M9c MODE=2 NX*NY overflows size_t");
    if (FW < 0 || 2 * FW >= NX || 2 * FW >= NY)
        return mode2_fail("M9c MODE=2 FW is invalid for this grid");
    if (FW > 0 && (!(DAMPING > 0.0f) || !(npower > 0.0f)
                   || !(k_max_PML >= 1.0f) || !(FPML >= 0.0f)))
        return mode2_fail("M9c MODE=2 CPML parameters are invalid");
    FP = stdout;
    write_par(FP);

    if (read_model_grid(MFILE, "lam", NX, NY, &lambda) != 0
        || read_model_grid(MFILE, "mu", NX, NY, &mu) != 0
        || read_model_grid(MFILE, "rho", NX, NY, &rho) != 0)
        goto failure;
    if (validate_cfl(lambda, mu, rho, cells, DH, DT, &vmax) != 0) goto failure;
    if (read_sources(SOURCE_FILE, NSHOTS, NX, NY, DH, &sources) != 0) goto failure;
    if(FREE_SURF)for(shot=0;shot<NSHOTS;shot++)if(sources[shot].j==0) {mode2_fail("M9 free surface rejects explosive source at j=1");goto failure;}
    if (read_receivers(REC_FILE, NX, NY, DH, REFREC,
                       &receiver_i, &receiver_j, &receiver_count) != 0)
        goto failure;
    if (checked_product((size_t)NT, (size_t)receiver_count, &data_samples) != 0
        || checked_product(data_samples, 2u, &data_samples) != 0) {
        mode2_fail("M9c MODE=2 NT*NREC*2 overflows size_t");
        goto failure;
    }
    shots = (struct denise_elastic_psv_migration_shot *)calloc(
        (size_t)NSHOTS, sizeof(*shots));
    if (!shots) {
        mode2_fail("M9c cannot allocate shot descriptors");
        goto failure;
    }
    for (shot = 0; shot < NSHOTS; ++shot) {
        float *vx = NULL, *vy = NULL, *packed = NULL;
        size_t component_samples;
        if (make_path(path, sizeof(path), "%s.shot_%d.bin",
                      MIGRATION_SOURCE_PREFIX, shot + 1) != 0
            || read_float_file(path, (size_t)NT, &sources[shot].samples) != 0
            || finite_float_array(sources[shot].samples, (size_t)NT,
                                  "prepared source signal") != 0)
            goto failure;
        if (checked_product((size_t)NT, (size_t)receiver_count,
                            &component_samples) != 0) {
            mode2_fail("M9c component sample count overflows size_t");
            goto failure;
        }
        if (make_path(path, sizeof(path), "%s.vx.shot_%d.bin",
                      MIGRATION_DATA_PREFIX, shot + 1) != 0
            || read_float_file(path, component_samples, &vx) != 0)
            goto shot_failure;
        if (make_path(path, sizeof(path), "%s.vy.shot_%d.bin",
                      MIGRATION_DATA_PREFIX, shot + 1) != 0
            || read_float_file(path, component_samples, &vy) != 0)
            goto shot_failure;
        packed = (float *)malloc(data_samples * sizeof(float));
        if (!packed) {
            mode2_fail("M9c cannot allocate prepared migration data for shot %d", shot + 1);
            goto shot_failure;
        }
        if (denise_elastic_psv_migration_pack_components(
                vx, vy, NT, receiver_count, packed) != 0) {
            mode2_fail("M9c shot %d data adapter failed: %s", shot + 1,
                       denise_elastic_psv_migration_last_error());
            goto shot_failure;
        }
        free(vx); free(vy);
        shots[shot].physical_shot_index = shot + 1;
        shots[shot].source_type = sources[shot].type;
        shots[shot].source_i = sources[shot].i;
        shots[shot].source_j = sources[shot].j;
        shots[shot].source_samples = sources[shot].samples;
        shots[shot].receiver_count = receiver_count;
        shots[shot].receiver_i = receiver_i;
        shots[shot].receiver_j = receiver_j;
        shots[shot].migration_data = packed;
        continue;
shot_failure:
        free(vx); free(vy); free(packed);
        goto failure;
    }

    request.nx=NX; request.ny=NY; request.nt=NT; request.fw=FW;
    request.dh=DH; request.dt=DT;
    request.l=L; request.invmat1=INVMAT1; request.fdorder=FDORDER;
    request.ndt=NDT; request.dtinv=DTINV; request.free_surface=FREE_SURF;
    request.boundary=BOUNDARY; request.mpi_size=NP;
    request.receiver_components=2; request.inv_stf=INV_STF;
    request.lambda=lambda; request.mu=mu; request.rho=rho;
    request.cpml_enabled=(FW > 0); request.pml_reflection=0.001f;
    request.pml_power=npower; request.pml_kmax=k_max_PML;
    request.pml_fpml=FPML; request.pml_damping_speed=DAMPING;
    request.shot_count=NSHOTS; request.shots=shots;
    if (a2_on) {
        struct denise_elastic_psv_lsrtm_options options;
        int status;
        if (LSRTM_RECTAPER_RADIUS != 0.0f) {
            taper = (double *)malloc(cells * sizeof(double));
            if (!taper || denise_elastic_psv_receiver_taper(NX, NY, (double)DH, receiver_count,
                    receiver_i, receiver_j, (double)LSRTM_RECTAPER_RADIUS,
                    (double)LSRTM_RECTAPER_FLOOR, taper) != 0) {
                mode2_fail("A-2 receiver taper: %s", denise_elastic_psv_lsrtm_last_error());
                goto failure;
            }
        }
        a2_options(&options, mu, taper);
        if (a3_on) {
            status = a3_run(&request, &options, lambda, mu, rho, cells, MIGRATION_IMAGE_PREFIX);
            free(taper);
            free_inputs(sources, NSHOTS, shots, lambda, mu, rho, receiver_i, receiver_j);
            return status;
        }
#ifdef DENISE_ENABLE_CUDA_M9_MODE2
        status = denise_cuda_m9_lsrtm(&request, &options, &lres);
#else
        status = denise_elastic_psv_lsrtm(&request, &options, &lres);
#endif
        if (status != 0) {
            mode2_fail("A-2 LSRTM failed: %s", denise_elastic_psv_lsrtm_last_error());
            goto failure;
        }
        if (lres.stopped) {
            a2_report(&a2, &lres);
            mode2_fail("A-2 LSRTM residual increased at iteration %d; run stopped, nothing published",
                       lres.iterations_done);
            goto failure;
        }
        result.image_lambda_raw = lres.image_lambda_raw; lres.image_lambda_raw = NULL;
        result.image_mu_raw = lres.image_mu_raw; lres.image_mu_raw = NULL;
        result.cell_count = cells; result.shots_completed = NSHOTS;
        illumination = lres.w_common; lres.w_common = NULL;
    } else {
    if (RTM_ILLUM) {
        illumination = (double *)malloc(cells * sizeof(double));
        if (!illumination) {
            mode2_fail("A-1 cannot allocate the illumination map");
            goto failure;
        }
    }
#ifdef DENISE_ENABLE_CUDA_M9_MODE2
    if ((RTM_ILLUM ? denise_cuda_m9_migrate_request_illuminated(&request, &result, illumination)
                   : denise_cuda_m9_migrate_request(&request, &result)) != 0) {
        mode2_fail("CUDA-M9e-4 migration failed: %s",denise_cuda_m9_migration_last_error());
#else
    if ((RTM_ILLUM ? denise_elastic_psv_migrate_illuminated(&request, &result, illumination)
                   : denise_elastic_psv_migrate(&request, &result)) != 0) {
        mode2_fail("M9c migration failed: %s",
                   denise_elastic_psv_migration_last_error());
#endif
        goto failure;
    }
    }
    if (write_f64_file(lambda_temp, result.image_lambda_raw, result.cell_count) != 0
        || write_f64_file(mu_temp, result.image_mu_raw, result.cell_count) != 0)
        goto failure;
    if (a1_on && (a1_build(&a1, result.image_lambda_raw, result.image_mu_raw, illumination,
                           lambda, mu, rho, NX, NY, DH) != 0
                  || a1_write_temps(&a1, result.cell_count) != 0))
        goto failure;
    if (a2_on && a2_write_temps(&a2, &lres, lres.iterate_lambda, lres.iterate_mu,
                                illumination, lres.w_lambda, lres.w_mu, cells) != 0)
        goto failure;
    if (a2_on) {
        int q;
        for (q = 0; q < lres.qc_count; ++q)
            if (b4w_write_qc(MIGRATION_IMAGE_PREFIX, lres.qc_shot[q] + 1, NT,
                             shots[lres.qc_shot[q]].receiver_count, lres.qc_weight[q],
                             lres.qc_background[q], lres.qc_born[q]) != 0)
                goto failure;
    }
    if (rename(lambda_temp, lambda_final) != 0) {
        mode2_fail("M9c cannot publish %s: %s", lambda_final, strerror(errno));
        goto failure;
    }
    lambda_published = 1;
    if (rename(mu_temp, mu_final) != 0) {
        mode2_fail("M9c cannot publish %s: %s", mu_final, strerror(errno));
        goto failure;
    }
    lambda_published = 0;
    if (a1_on && a1_publish(&a1) != 0) goto failure;
    if (a2_on && a2_publish(&a2) != 0) goto failure;
    if (a2_on) {
        fprintf(FP ? FP : stdout,
                "\nM9 elastic P/SV MODE=2 with A-2 complete (%d shots)\n"
                "  image lambda: %s\n  image mu: %s\n  CFL vmax diagnostic: %.9g m/s\n",
                NSHOTS, lambda_final, mu_final, (double)vmax);
        a2_report(&a2, &lres);
    } else
    fprintf(FP ? FP : stdout,
            "\nM9c clean elastic P/SV migration complete\n"
            "  shots: %d (strict ascending physical index)\n"
            "  model: lambda/mu/rho, row-major operator view\n"
            "  prepared data: chronological [time][receiver][vx,vy]\n"
            "  image lambda: %s; NX=%d NY=%d float64 bytes=%lu\n"
            "  image mu: %s; NX=%d NY=%d float64 bytes=%lu\n"
            "  trajectory bytes per shot: %lu\n"
            "  trajectory backend: %s\n"
            "  replay segments/checkpoints/max length: %d / %d / %d\n"
            "  checkpoint payload/total payload bytes: %lu / %lu\n"
            "  replay object/pointer/schedule bytes: %lu / %lu / %lu\n"
            "  segment operand/retained replay bytes: %lu / %lu\n"
            "  initial/replayed forward steps per shot: %lu / %lu\n"
            "  global image bytes: %lu\n"
            "  maximum shot data bytes: %lu\n"
#ifdef DENISE_ENABLE_CUDA_M9_MODE2
            "  CPML peak CPU-only diagnostic (not sampled by CUDA): %.9g\n"
#else
            "  CPML memory peak: %.9g\n"
#endif
            "  CFL vmax diagnostic: %.9g m/s\n",
            NSHOTS, lambda_final, NX, NY,
            (unsigned long)(result.cell_count * sizeof(double)),
            mu_final, NX, NY,
            (unsigned long)(result.cell_count * sizeof(double)),
            (unsigned long)result.trajectory_bytes,
            result.segment_count > 0 ? "SEGMENTED" : "FULL",
            result.segment_count, result.checkpoint_count,
            result.max_segment_length,
            (unsigned long)result.checkpoint_payload_bytes,
            (unsigned long)result.checkpoint_bytes,
            (unsigned long)result.checkpoint_metadata_bytes,
            (unsigned long)result.checkpoint_pointer_bytes,
            (unsigned long)result.segment_schedule_bytes,
            (unsigned long)result.segment_operand_bytes,
            (unsigned long)result.peak_replay_storage_bytes,
            (unsigned long)result.initial_forward_steps,
            (unsigned long)result.replayed_steps,
            (unsigned long)result.global_image_bytes,
            (unsigned long)result.maximum_shot_data_bytes,
            (double)result.cpml_memory_peak, (double)vmax);
    if (a1_on) a1_report(&a1);

    a1_release(&a1); free(illumination);
    a2_release(&a2); free(taper); denise_elastic_psv_lsrtm_result_destroy(&lres);
    denise_elastic_psv_migration_result_destroy(&result);
    free_inputs(sources, NSHOTS, shots, lambda, mu, rho, receiver_i, receiver_j);
    return 0;

failure:
    if (a1_on) a1_remove(&a1);
    a1_release(&a1); free(illumination);
    if (a2_on) a2_remove(&a2);
    a2_release(&a2); free(taper); denise_elastic_psv_lsrtm_result_destroy(&lres);
    denise_elastic_psv_migration_result_destroy(&result);
    remove(lambda_temp); remove(mu_temp);
    if (lambda_published) remove(lambda_final);
    remove(lambda_final); remove(mu_final);
    free_inputs(sources, NSHOTS, shots, lambda, mu, rho, receiver_i, receiver_j);
    return -1;
}

/* Root file operations are separated by collective status gates. The adapter
 * deliberately passes WORLD only after excluding independent shot groups. */
static int mode2_collective(int bad) {
    int any;
    char detail[1024];
    bad=bad!=0;
    MPI_Allreduce(&bad,&any,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
    snprintf(detail,sizeof(detail),"%s",mode2_error[0]?mode2_error:"remote rank setup/I/O failure");
    return any?mode2_fail("M9d2 collective MODE=2 failure: %s",detail):0;
}
/* Main's legacy count_src aborts before adapter cleanup on a missing geometry
 * file. MODE=2 uses this collective count preflight instead, including 1x1.
 * Successful inputs produce the same NSHOTS and no additional diagnostics. */
int denise_elastic_psv_migration_mode2_count_sources(void) {
    extern char SOURCE_FILE[STRING_SIZE],MIGRATION_IMAGE_PREFIX[STRING_SIZE2];
    extern int NSHOTS;
    FILE *stream=NULL;
    char line[1024],*end,path[1024];
    long declared=0;
    int rank,bad=0,k;
    const char *suffix[4]={"%s.image_lambda_raw.bin","%s.image_mu_raw.bin",
                          "%s.image_lambda_raw.bin.tmp","%s.image_mu_raw.bin.tmp"};
    mode2_error[0]='\0';MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    if(rank==0){
        stream=fopen(SOURCE_FILE,"r");
        if(!stream)bad=mode2_fail("M9d2 cannot open source geometry %s: %s",SOURCE_FILE,strerror(errno));
        else {
            if(!fgets(line,sizeof(line),stream))bad=mode2_fail("M9d2 source geometry is empty");
            else {
                errno=0;declared=strtol(line,&end,10);
                while(*end==' '||*end=='\t'||*end=='\r'||*end=='\n')end++;
                if(errno||*end||declared<1||declared>INT_MAX)bad=mode2_fail("M9d2 source geometry has invalid declared shot count");
            }
            if(fclose(stream)!=0&&!bad)bad=mode2_fail("M9d2 cannot close source geometry");
        }
        if(!bad)NSHOTS=(int)declared;
        else for(k=0;k<4;k++)if(make_path(path,sizeof(path),suffix[k],MIGRATION_IMAGE_PREFIX,0)==0)remove(path);
    }
    if(mode2_collective(bad))return -1;
    MPI_Bcast(&NSHOTS,1,MPI_INT,0,MPI_COMM_WORLD);return 0;
}
static int mode2_model_scatter(float *global,float *local,int gx,int nx,int ny,int px,int size,int rank) {
    float *packed=NULL;int r,j;
    if(rank==0)packed=malloc((size_t)gx*ny*(size_t)(size/px)*sizeof(float));
    if(mode2_collective(rank==0&&!packed))return -1;
    if(rank==0)for(r=0;r<size;r++)for(j=0;j<ny;j++)memcpy(packed+(size_t)r*nx*ny+(size_t)j*nx,global+(size_t)(r/px*ny+j)*gx+r%px*nx,(size_t)nx*sizeof(float));
    MPI_Scatter(packed,nx*ny,MPI_FLOAT,local,nx*ny,MPI_FLOAT,0,MPI_COMM_WORLD);
    free(packed);return 0;
}
static int mode2_trace_scatter(float *global,float *local,int nt,int nrec,const int *ri,const int *rj,int nx,int ny,int px,int size,int rank) {
    float *buffer=NULL;int r,t,q,k,n;
    if(rank==0)buffer=malloc((size_t)nt*nrec*2*sizeof(float));
    if(mode2_collective(rank==0&&!buffer))return -1;
    for(r=0;r<size;r++){
        n=0;for(q=0;q<nrec;q++)if(ri[q]/nx+px*(rj[q]/ny)==r)n++;
        if(rank==0){
            int index=0;
            for(t=0;t<nt;t++)for(q=0;q<nrec;q++)if(ri[q]/nx+px*(rj[q]/ny)==r)for(k=0;k<2;k++)buffer[index++]=global[((size_t)t*nrec+q)*2+k];
        }
        if(r==0){if(rank==0)memcpy(local,buffer,(size_t)nt*n*2*sizeof(float));}
        else {if(rank==0)MPI_Send(buffer,nt*n*2,MPI_FLOAT,r,41,MPI_COMM_WORLD);if(rank==r)MPI_Recv(local,nt*n*2,MPI_FLOAT,0,41,MPI_COMM_WORLD,MPI_STATUS_IGNORE);}
    }
    free(buffer);return 0;
}
/* Inverse of mode2_trace_scatter: local packed traces to global order on rank 0. */
static int mode2_trace_gather(const float *local,float *global,int nt,int nrec,const int *ri,const int *rj,int nx,int ny,int px,int size,int rank) {
    float *buffer=NULL;int r,t,q,k,n;
    if(rank==0)buffer=malloc((size_t)nt*nrec*2*sizeof(float));
    if(mode2_collective(rank==0&&!buffer))return -1;
    for(r=0;r<size;r++){
        n=0;for(q=0;q<nrec;q++)if(ri[q]/nx+px*(rj[q]/ny)==r)n++;
        if(r==0){if(rank==0)memcpy(buffer,local,(size_t)nt*n*2*sizeof(float));}
        else {if(rank==r)MPI_Send((void *)local,nt*n*2,MPI_FLOAT,0,42,MPI_COMM_WORLD);if(rank==0)MPI_Recv(buffer,nt*n*2,MPI_FLOAT,r,42,MPI_COMM_WORLD,MPI_STATUS_IGNORE);}
        if(rank==0){
            int index=0;
            for(t=0;t<nt;t++)for(q=0;q<nrec;q++)if(ri[q]/nx+px*(rj[q]/ny)==r)for(k=0;k<2;k++)global[((size_t)t*nrec+q)*2+k]=buffer[index++];
        }
    }
    free(buffer);return 0;
}
static int mode2_image_gather(const double *local,double *global,int gx,int nx,int ny,int px,int size,int rank) {
    double *tiles=NULL;int r,j;
    if(rank==0)tiles=malloc((size_t)nx*ny*size*sizeof(double));
    if(mode2_collective(rank==0&&!tiles))return -1;
    MPI_Gather(local,nx*ny,MPI_DOUBLE,tiles,nx*ny,MPI_DOUBLE,0,MPI_COMM_WORLD);
    if(rank==0)for(r=0;r<size;r++)for(j=0;j<ny;j++)memcpy(global+(size_t)(r/px*ny+j)*gx+r%px*nx,tiles+(size_t)r*nx*ny+(size_t)j*nx,(size_t)nx*sizeof(double));
    free(tiles);return 0;
}
int denise_elastic_psv_migration_mode2_mpi(void) {
    extern int NX,NY,NT,NSHOTS,L,INVMAT1,FDORDER,NDT,DTINV,FREE_SURF,BOUNDARY,NP,NPROCX,NPROCY,NCOLORS;
    extern int READMOD,READREC,SRCREC,RUN_MULTIPLE_SHOTS,SEISMO,INV_STF,FW,QUELLART;
    extern float DH,TIME,DT,DAMPING,FPML,npower,k_max_PML,REFREC[4];
    extern char MFILE[STRING_SIZE],SOURCE_FILE[STRING_SIZE],REC_FILE[STRING_SIZE];
    extern char MIGRATION_SOURCE_PREFIX[STRING_SIZE2],MIGRATION_DATA_PREFIX[STRING_SIZE2],MIGRATION_IMAGE_PREFIX[STRING_SIZE2];
    extern int RTM_ILLUM,RTM_IMAGE_IMPEDANCE;
    extern float LSRTM_RECTAPER_RADIUS,LSRTM_RECTAPER_FLOOR;
    struct a1_products a1;
    int a1_on=a1_enabled();
    double *local_w=NULL,*global_w=NULL;
    struct a2_outputs a2;
    struct denise_elastic_psv_lsrtm_result lres;
    int a2_on=a2_enabled();
    double *taper_global=NULL,*taper_local=NULL,*iter_global[2]={NULL,NULL},*class_global[2]={NULL,NULL};
    struct denise_elastic_psv_migration_request request;
    struct denise_elastic_psv_migration_result result;
    struct denise_elastic_psv_born_mpi_diagnostics diagnostics,*all_diagnostics=NULL;
    struct mode2_source *sources=NULL;
    struct denise_elastic_psv_migration_shot *shots=NULL;
    float *model[3]={NULL,NULL,NULL},*global_model[3]={NULL,NULL,NULL};
    double *image[2]={NULL,NULL};
    int *ri=NULL,*rj=NULL,rank,size,nrec=0,local_nrec=0,s,k,bad=0,nx=0,ny=0;
    size_t cells=0,local_cells=0;
    float vmax=0;
    char path[1024],final[2][1024],temp[2][1024];
    memset(&request,0,sizeof(request));memset(&result,0,sizeof(result));memset(final,0,sizeof(final));memset(temp,0,sizeof(temp));
    memset(&a1,0,sizeof(a1));
    memset(&a2,0,sizeof(a2));memset(&lres,0,sizeof(lres));memset(&diagnostics,0,sizeof(diagnostics));
    mode2_error[0]='\0';
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
    /* Establish paths and remove stale pairs on root even for invalid topology. */
    if(rank==0){
        bad=make_path(final[0],sizeof(final[0]),"%s.image_lambda_raw.bin",MIGRATION_IMAGE_PREFIX,0)||make_path(final[1],sizeof(final[1]),"%s.image_mu_raw.bin",MIGRATION_IMAGE_PREFIX,0)||make_path(temp[0],sizeof(temp[0]),"%s.image_lambda_raw.bin.tmp",MIGRATION_IMAGE_PREFIX,0)||make_path(temp[1],sizeof(temp[1]),"%s.image_mu_raw.bin.tmp",MIGRATION_IMAGE_PREFIX,0);
        if(!bad)for(k=0;k<2;k++){remove(final[k]);remove(temp[k]);}
        if(!bad&&a1_on){bad=a1_validate()||a1_plan(&a1,MIGRATION_IMAGE_PREFIX);if(!bad)a1_remove(&a1);}
        if(!bad&&a2_on){bad=a2_validate(DH)||a2_plan(&a2,MIGRATION_IMAGE_PREFIX);if(!bad)a2_remove(&a2);}
    }
    if(mode2_collective(bad))goto failure;
    bad=NCOLORS!=1||NP!=size||NPROCX<1||NPROCY<1||(long long)NPROCX*NPROCY!=size;
    bad|=NX<5||NY<5||L!=0||INVMAT1!=3||FDORDER!=4||NDT!=1||DTINV!=1||(FREE_SURF!=0&&FREE_SURF!=1)||BOUNDARY!=0||INV_STF!=0||!READMOD||READREC!=1||SRCREC!=1||RUN_MULTIPLE_SHOTS!=1||SEISMO!=1||QUELLART!=3||NSHOTS<1;
    bad|=!isfinite(TIME)||!isfinite(DT)||!isfinite(DH)||!(TIME>0)||!(DT>0)||!(DH>0)||TIME/DT>(float)(INT_MAX-1);
    if(NPROCX>0&&NPROCY>0){nx=NX/NPROCX;ny=NY/NPROCY;bad|=NX%NPROCX!=0||NY%NPROCY!=0||nx<2||ny<(FREE_SURF?4:2);}
    if(mode2_collective(bad)){mode2_fail("M9 unsupported MPI topology/configuration (NCOLORS=1, equal FD4 tiles, L=0, FREE_SURF=0/1, BOUNDARY=0 required)");goto failure;}
    NT=iround(TIME/DT);cells=(size_t)NX*NY;local_cells=(size_t)nx*ny;
    bad=NT<1||cells>INT_MAX||FW<0||2LL*FW>=NX||2LL*FW>=NY;
    if(mode2_collective(bad))goto failure;
    for(k=0;k<3;k++)model[k]=malloc(local_cells*sizeof(float));
    if(mode2_collective(!model[0]||!model[1]||!model[2]))goto failure;
    if(rank==0){
        bad=read_model_grid(MFILE,"lam",NX,NY,&global_model[0])||read_model_grid(MFILE,"mu",NX,NY,&global_model[1])||read_model_grid(MFILE,"rho",NX,NY,&global_model[2]);
        if(!bad)bad=validate_cfl(global_model[0],global_model[1],global_model[2],cells,DH,DT,&vmax);
    }
    if(mode2_collective(bad))goto failure;
    for(k=0;k<3;k++){
        if(mode2_model_scatter(global_model[k],model[k],NX,nx,ny,NPROCX,size,rank))goto failure;
        /* A-1 impedance needs the global background on the writing root. */
        if(!(a1_on&&RTM_IMAGE_IMPEDANCE)){free(global_model[k]);global_model[k]=NULL;}
    }
    MPI_Bcast(&vmax,1,MPI_FLOAT,0,MPI_COMM_WORLD);
    if(rank==0)bad=read_sources(SOURCE_FILE,NSHOTS,NX,NY,DH,&sources)||read_receivers(REC_FILE,NX,NY,DH,REFREC,&ri,&rj,&nrec);
    if(rank==0 && !bad && FREE_SURF)for(s=0;s<NSHOTS;s++)if(sources[s].j==0)bad=mode2_fail("M9 free surface rejects explosive source at j=1")!=0;
    if(mode2_collective(bad))goto failure;
    MPI_Bcast(&nrec,1,MPI_INT,0,MPI_COMM_WORLD);
    if(rank!=0){sources=calloc((size_t)NSHOTS,sizeof(*sources));ri=malloc((size_t)nrec*sizeof(int));rj=malloc((size_t)nrec*sizeof(int));}
    shots=calloc((size_t)NSHOTS,sizeof(*shots));
    if(mode2_collective(!sources||!ri||!rj||!shots||(uint64_t)NT*(uint64_t)nrec*2>INT_MAX))goto failure;
    MPI_Bcast(ri,nrec,MPI_INT,0,MPI_COMM_WORLD);MPI_Bcast(rj,nrec,MPI_INT,0,MPI_COMM_WORLD);
    for(k=0;k<nrec;k++)if(ri[k]/nx+NPROCX*(rj[k]/ny)==rank)local_nrec++;
    for(s=0;s<NSHOTS;s++){
        int geometry[3];float *vx=NULL,*vy=NULL,*packed=NULL,*local=NULL;
        if(rank==0){geometry[0]=sources[s].i;geometry[1]=sources[s].j;geometry[2]=sources[s].type;}
        MPI_Bcast(geometry,3,MPI_INT,0,MPI_COMM_WORLD);
        sources[s].i=geometry[0];sources[s].j=geometry[1];sources[s].type=geometry[2];
        if(rank==0)bad=make_path(path,sizeof(path),"%s.shot_%d.bin",MIGRATION_SOURCE_PREFIX,s+1)||read_float_file(path,(size_t)NT,&sources[s].samples)||finite_float_array(sources[s].samples,(size_t)NT,"prepared source");
        else sources[s].samples=malloc((size_t)NT*sizeof(float));
        if(mode2_collective(bad||!sources[s].samples))goto failure;
        MPI_Bcast(sources[s].samples,NT,MPI_FLOAT,0,MPI_COMM_WORLD);
        local=malloc((size_t)NT*(local_nrec?local_nrec:1)*2*sizeof(float));
        shots[s].migration_data=local;
        if(mode2_collective(!local))goto failure;
        if(rank==0){
            bad=make_path(path,sizeof(path),"%s.vx.shot_%d.bin",MIGRATION_DATA_PREFIX,s+1)||read_float_file(path,(size_t)NT*nrec,&vx);
            if(!bad)bad=make_path(path,sizeof(path),"%s.vy.shot_%d.bin",MIGRATION_DATA_PREFIX,s+1)||read_float_file(path,(size_t)NT*nrec,&vy);
            if(!bad){packed=malloc((size_t)NT*nrec*2*sizeof(float));bad=!packed;if(!bad)bad=denise_elastic_psv_migration_pack_components(vx,vy,NT,nrec,packed)!=0;}
        }
        if(mode2_collective(bad)){free(vx);free(vy);free(packed);goto failure;}
        bad=mode2_trace_scatter(packed,local,NT,nrec,ri,rj,nx,ny,NPROCX,size,rank);
        free(vx);free(vy);free(packed);if(bad)goto failure;
        shots[s].physical_shot_index=s+1;shots[s].source_type=1;shots[s].source_i=geometry[0];shots[s].source_j=geometry[1];shots[s].source_samples=sources[s].samples;shots[s].receiver_count=nrec;shots[s].receiver_i=ri;shots[s].receiver_j=rj;
    }
    request.nx=NX;request.ny=NY;request.nt=NT;request.fw=FW;request.dh=DH;request.dt=DT;request.l=L;request.invmat1=INVMAT1;request.fdorder=FDORDER;request.ndt=NDT;request.dtinv=DTINV;request.free_surface=FREE_SURF;request.boundary=BOUNDARY;request.mpi_size=size;request.receiver_components=2;request.inv_stf=INV_STF;
    request.lambda=model[0];request.mu=model[1];request.rho=model[2];request.cpml_enabled=FW>0;request.pml_reflection=.001f;request.pml_power=npower;request.pml_kmax=k_max_PML;request.pml_fpml=FPML;request.pml_damping_speed=DAMPING;request.shot_count=NSHOTS;request.shots=shots;
    if(a2_on){
        struct denise_elastic_psv_lsrtm_options options;
        int ox=(rank%NPROCX)*nx,oy=(rank/NPROCX)*ny,j;
        if(LSRTM_RECTAPER_RADIUS!=0.0f){
            taper_global=malloc(cells*sizeof(double));taper_local=malloc(local_cells*sizeof(double));
            bad=!taper_global||!taper_local;
            if(!bad)bad=denise_elastic_psv_receiver_taper(NX,NY,(double)DH,nrec,ri,rj,(double)LSRTM_RECTAPER_RADIUS,(double)LSRTM_RECTAPER_FLOOR,taper_global)!=0;
            if(!bad)for(j=0;j<ny;j++)memcpy(taper_local+(size_t)j*nx,taper_global+(size_t)(oy+j)*NX+ox,(size_t)nx*sizeof(double));
            if(mode2_collective(bad)){mode2_fail("A-2 receiver taper: %s",denise_elastic_psv_lsrtm_last_error());goto failure;}
        }
        a2_options(&options,model[1],taper_local);
        if(denise_elastic_psv_lsrtm_mpi(&request,MPI_COMM_WORLD,NPROCX,NPROCY,&options,&lres)){mode2_fail("A-2 MPI LSRTM: %s",denise_elastic_psv_lsrtm_last_error());goto failure;}
        if(lres.stopped){if(rank==0)a2_report(&a2,&lres);mode2_fail("A-2 LSRTM residual increased at iteration %d; run stopped, nothing published",lres.iterations_done);goto failure;}
        result.image_lambda_raw=lres.image_lambda_raw;lres.image_lambda_raw=NULL;
        result.image_mu_raw=lres.image_mu_raw;lres.image_mu_raw=NULL;
        result.cell_count=local_cells;
        local_w=lres.w_common;lres.w_common=NULL;
    } else {
    if(RTM_ILLUM){local_w=malloc(local_cells*sizeof(double));if(mode2_collective(!local_w))goto failure;}
    if(RTM_ILLUM?denise_elastic_psv_migrate_mpi_illuminated(&request,MPI_COMM_WORLD,NPROCX,NPROCY,&result,&diagnostics,local_w)
                :denise_elastic_psv_migrate_mpi(&request,MPI_COMM_WORLD,NPROCX,NPROCY,&result,&diagnostics)){mode2_fail("M9d2 MPI migration: %s",denise_elastic_psv_born_mpi_last_error());goto failure;}
    }
    if(rank==0){image[0]=malloc(cells*sizeof(double));image[1]=malloc(cells*sizeof(double));all_diagnostics=malloc((size_t)size*sizeof(diagnostics));}
    if(mode2_collective(rank==0&&(!image[0]||!image[1]||!all_diagnostics)))goto failure;
    if(mode2_image_gather(result.image_lambda_raw,image[0],NX,nx,ny,NPROCX,size,rank)||mode2_image_gather(result.image_mu_raw,image[1],NX,nx,ny,NPROCX,size,rank))goto failure;
    if(RTM_ILLUM){
        if(rank==0)global_w=malloc(cells*sizeof(double));
        if(mode2_collective(rank==0&&!global_w))goto failure;
        if(mode2_image_gather(local_w,global_w,NX,nx,ny,NPROCX,size,rank))goto failure;
    }
    if(a2_on&&lres.iterations_done>0){
        size_t done=(size_t)lres.iterations_done;
        if(rank==0){iter_global[0]=malloc(done*cells*sizeof(double));iter_global[1]=malloc(done*cells*sizeof(double));}
        if(mode2_collective(rank==0&&(!iter_global[0]||!iter_global[1])))goto failure;
        for(k=0;k<(int)done;k++)
            if(mode2_image_gather(lres.iterate_lambda+(size_t)k*local_cells,rank==0?iter_global[0]+(size_t)k*cells:NULL,NX,nx,ny,NPROCX,size,rank)
               ||mode2_image_gather(lres.iterate_mu+(size_t)k*local_cells,rank==0?iter_global[1]+(size_t)k*cells:NULL,NX,nx,ny,NPROCX,size,rank))goto failure;
        if(lres.w_lambda&&lres.w_mu){
            if(rank==0){class_global[0]=malloc(cells*sizeof(double));class_global[1]=malloc(cells*sizeof(double));}
            if(mode2_collective(rank==0&&(!class_global[0]||!class_global[1])))goto failure;
            if(mode2_image_gather(lres.w_lambda,class_global[0],NX,nx,ny,NPROCX,size,rank)||mode2_image_gather(lres.w_mu,class_global[1],NX,nx,ny,NPROCX,size,rank))goto failure;
        }
    }
    if(a2_on&&lres.qc_count>0){
        /* B4-W QC gathers: collect the local traces on rank 0 and write them there. */
        float *g[3]={NULL,NULL,NULL};int q,f;
        if(rank==0)for(f=0;f<3;f++)g[f]=malloc((size_t)NT*nrec*2*sizeof(float));
        bad=rank==0&&(!g[0]||!g[1]||!g[2]);
        for(q=0;!mode2_collective(bad)&&q<lres.qc_count;q++){
            bad=mode2_trace_gather(lres.qc_weight[q],g[0],NT,nrec,ri,rj,nx,ny,NPROCX,size,rank)
              ||mode2_trace_gather(lres.qc_background[q],g[1],NT,nrec,ri,rj,nx,ny,NPROCX,size,rank)
              ||mode2_trace_gather(lres.qc_born[q],g[2],NT,nrec,ri,rj,nx,ny,NPROCX,size,rank);
            if(!bad&&rank==0)bad=b4w_write_qc(MIGRATION_IMAGE_PREFIX,lres.qc_shot[q]+1,NT,nrec,g[0],g[1],g[2])!=0;
        }
        for(f=0;f<3;f++)free(g[f]);
        if(mode2_collective(bad))goto failure;
    }
    MPI_Gather(&diagnostics,(int)sizeof(diagnostics),MPI_BYTE,all_diagnostics,(int)sizeof(diagnostics),MPI_BYTE,0,MPI_COMM_WORLD);
    /* All ranks have completed before root writes/publishes the pair. */
    if(mode2_collective(0))goto failure;
    if(rank==0){
        bad=write_f64_file(temp[0],image[0],cells)||write_f64_file(temp[1],image[1],cells);
        if(!bad&&a1_on)bad=a1_build(&a1,image[0],image[1],global_w,global_model[0],global_model[1],global_model[2],NX,NY,DH)||a1_write_temps(&a1,cells);
        if(!bad&&a2_on)bad=a2_write_temps(&a2,&lres,iter_global[0],iter_global[1],global_w,class_global[0],class_global[1],cells)!=0;
        if(!bad&&rename(temp[0],final[0]))bad=mode2_fail("M9d2 cannot publish lambda: %s",strerror(errno));
        if(!bad&&rename(temp[1],final[1]))bad=mode2_fail("M9d2 cannot publish mu: %s",strerror(errno));
        if(!bad&&a1_on)bad=a1_publish(&a1);
        if(!bad&&a2_on)bad=a2_publish(&a2)!=0;
    }
    if(mode2_collective(bad))goto failure;
    if(rank==0){
        printf("M9d2 distributed elastic P/SV MODE=2 complete: %dx%d; %d ascending shots; chronological [time][receiver][vx,vy]; float64 native row-major images\n",NPROCX,NPROCY,NSHOTS);
        if(a2_on)a2_report(&a2,&lres);
        else for(k=0;k<size;k++){struct denise_elastic_psv_born_mpi_diagnostics *d=&all_diagnostics[k];printf("  rank %d FULL/replay/retained bytes: %lu / %lu / %lu; backend %s; payload/object/pointer/schedule/operand: %lu / %lu / %lu / %lu / %lu; local traces bytes %lu; forward/adjoint halo bytes/step %lu / %lu\n",k,(unsigned long)d->full_bytes,(unsigned long)d->replay_estimate,(unsigned long)d->retained_backend_bytes,d->replay.segmented?"SEGMENTED":"FULL",(unsigned long)d->replay.checkpoint_bytes,(unsigned long)d->replay.checkpoint_metadata_bytes,(unsigned long)d->replay.checkpoint_pointer_bytes,(unsigned long)d->replay.segment_schedule_bytes,(unsigned long)d->replay.segment_operand_bytes,(unsigned long)d->local_data_bytes,(unsigned long)d->forward_halo_bytes_per_step,(unsigned long)d->adjoint_halo_bytes_per_step);}
        if(!a2_on)printf("  communicator FULL min/max/sum: %llu / %llu / %llu; replay min/max/sum: %llu / %llu / %llu\n",diagnostics.full_min,diagnostics.full_max,diagnostics.full_sum,diagnostics.replay_min,diagnostics.replay_max,diagnostics.replay_sum);
        if(a1_on)a1_report(&a1);
    }
    bad=0;goto cleanup;
failure:
    bad=-1;if(rank==0)for(k=0;k<2;k++){if(final[k][0])remove(final[k]);if(temp[k][0])remove(temp[k]);}
    if(rank==0&&a1_on)a1_remove(&a1);
    if(rank==0&&a2_on)a2_remove(&a2);
cleanup:
    a1_release(&a1);free(local_w);free(global_w);
    a2_release(&a2);denise_elastic_psv_lsrtm_result_destroy(&lres);free(taper_global);free(taper_local);
    free(iter_global[0]);free(iter_global[1]);free(class_global[0]);free(class_global[1]);
    denise_elastic_psv_migration_result_destroy(&result);
    for(k=0;k<3;k++){free(model[k]);free(global_model[k]);}
    for(k=0;k<2;k++)free(image[k]);
    free(all_diagnostics);
    free_inputs(sources,NSHOTS,shots,NULL,NULL,NULL,ri,rj);return bad;
}
