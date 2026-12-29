# Makefile for DENISE Black-Edition

#--------------------------------------------------------
# edit here:

# source code for model generation
MODEL = model_ainos_visc.c
MODEL_EL = model_ainos.c
MODEL_AC = model_acoustic.c
MODEL_VTI = zinc_vti.c
MODEL_TTI = zinc_tti.c
EXEC= ../bin

# Compiler (LAM: CC=hcc, CRAY T3E: CC=cc)

# ON Linux cluster running LAM
#CC=hcc
#LFLAGS=-lm -lmpi 
#CFLAGS=-Wall -O4 

# On CRAY T3E
# CC=cc

# On Linux NEC-cluster with OpenMPI and gcc 12.3.0
CC=mpicc
LFLAGS=-lm -lcseife -lfftw3 -lstdc++
CFLAGS=-O3 -w -fno-stack-protector -D_FORTIFY_SOURCE=0 -fcommon
SFLAGS=-L./../libcseife
IFLAGS=-I./../libcseife -I./../include

# Optional CUDA foundation.  None of these variables or objects participate in
# the ordinary denise target.  Select only architectures supported by NVCC in
# the active toolkit, for example CUDA_ARCHS="86" locally.
NVCC ?= nvcc
CUDA_ARCHS ?= 86
CUDA_CXXFLAGS ?= -O2 -std=c++14
# Shared PSV CUDA core: NoFMA covers denise_cuda MODE=0 forward and MODE=1
# exact FWI, plus cuda_psv_forward and cuda_psv_fd4_l1 harness binaries.
# Owner R7: both uses share this option; M9 objects/rules are independent.
# The qualified 300x200 adapter measured +4.304% median NoFMA/FMA runtime.
# Opt in to contraction with CUDA_PSV_FMAD=true.
# Distinct object names prevent stale-cache reuse when this option changes.
CUDA_PSV_FMAD ?= false
ifneq ($(CUDA_PSV_FMAD),false)
ifneq ($(CUDA_PSV_FMAD),true)
$(error CUDA_PSV_FMAD must be exactly false or true)
endif
endif
CUDA_GENCODE = $(foreach arch,$(CUDA_ARCHS),-gencode=arch=compute_$(arch),code=sm_$(arch))
CUDA_BUILD_DIR = .cuda
CUDA_BACKEND_OBJ = $(CUDA_BUILD_DIR)/denise_cuda_backend.o
CUDA_HARNESS_OBJ = $(CUDA_BUILD_DIR)/cuda_foundation_harness.o
CUDA_UTIL_OBJ = $(CUDA_BUILD_DIR)/util.o
CUDA_FOUNDATION_BIN = $(EXEC)/denise_cuda_foundation
CUDA_PSV_OBJ = $(CUDA_BUILD_DIR)/psv_fd4_l1_$(CUDA_PSV_FMAD).o
CUDA_PSV_LINK_CONFIG = $(CUDA_BUILD_DIR)/psv_active_fmad.out
CUDA_PSV_HARNESS_OBJ = $(CUDA_BUILD_DIR)/cuda_psv_fd4_l1_harness.o
CUDA_PSV_CPU_OBJ = $(CUDA_BUILD_DIR)/update_v_PML_PSV.o \
	$(CUDA_BUILD_DIR)/update_s_visc_PML_PSV.o \
	$(CUDA_BUILD_DIR)/prepare_update_s_visc_PSV.o
CUDA_PSV_BIN = $(EXEC)/denise_cuda_psv_fd4_l1
CUDA_PSV_DISPATCH_OBJ = $(CUDA_BUILD_DIR)/psv_cuda_dispatch.o
CUDA_PSV_EXACT_FWI_OBJ = $(CUDA_BUILD_DIR)/psv_cuda_exact_fwi.o
CUDA_PSV_SOLVER_OBJ = $(CUDA_BUILD_DIR)/psv_cuda_solver.o
CUDA_FORWARD_HARNESS_OBJ = $(CUDA_BUILD_DIR)/cuda_psv_forward_harness.o
CUDA_DENISE_BIN ?= $(EXEC)/denise_cuda
# SH-CUDA-01: exact viscoelastic SH on the device, always without contraction
# (docs/sh_cuda_01_contract.md); sh_backend.c is rebuilt with the CUDA path.
CUDA_SH_OBJ = $(CUDA_BUILD_DIR)/sh_visc_exact.o
CUDA_SH_BACKEND_OBJ = $(CUDA_BUILD_DIR)/sh_backend_cuda.o
CUDA_FORWARD_BIN ?= $(EXEC)/denise_cuda_psv_forward
MPI_LINK_FLAGS = $(shell $(CC) --showme:link 2>/dev/null)

# On Linux NEC-cluster with Intel-MPI (Pre-2023)
#CC=mpiicc
#LFLAGS=-lm -lcseife -lfftw3 -ftz -lstdc++
#CFLAGS=-O3 -xAVX -ipo -fno-fnalias -restrict -no-multibyte-chars
#SFLAGS=-L./../libcseife -L$//gxfs_work1/cau/sungw331/fftw-3.3.4/lib
#IFLAGS=-I./../libcseife -I$//gxfs_work1/cau/sungw331/fftw-3.3.4/include -I./../include

# On Desktop computer with LinuxMint 17, OpenMPI and gcc 4.8.2
# CC=mpicc -Minfo=all -ta=multicore #tesla:cc60,managed
# LFLAGS=-lm -lcseife -lfftw3 -lstdc++
# CFLAGS=-O3 -w -D_FORTIFY_SOURCE=0
# SFLAGS=-L./../libcseife -L/scratch/dragon/amd/kazeiv/gpuhackathon2018/fftw_sw/fftw-3.3.7/lib/
# IFLAGS=-I./../libcseife -I./../include -I/scratch/dragon/amd/kazeiv/gpuhackathon2018/fftw_sw/fftw-3.3.7/include/

# On Desktop computer with LinuxMint 17, OpenMPI and gcc 4.8.2
#CC=mpicc
#LFLAGS=-lm -lcseife -lfftw3 -lstdc++
#CFLAGS=-O3 -w -fno-stack-protector -D_FORTIFY_SOURCE=0 -fcommon
#SFLAGS=-L./../libcseife
#IFLAGS=-I./../libcseife -I./../include

# On HLRN system
#CC=mpcc
#LFLAGS=-lm

# ALTIX
#CC=icc
#CFLAGS=-mp -O3 -ipo
#LFLAGS=-lmpi -lm -i-static

# after this line, no further editing should be necessary
# --------------------------------------------------------

.c.o:
	$(CC) $(CFLAGS) -c $< $(IFLAGS)

VPATH = snapmerge:PSV:VTI:TTI:AC:SH:models
        
SNAPMERGE_SCR = \
	merge.c \
	read_par.c \
	readdsk.c \
	snapmerge.c \
	writedsk.c \
	util.c

DENISE := $(wildcard *.c)

# add PSV source files
DENISE += alloc_fwiPSV.c \
	  alloc_matPSV.c \
	  alloc_mpiPSV.c \
	  alloc_PSV.c \
 	  alloc_seisPSV.c \
	  alloc_seisPSVfull.c \
	  alloc_seisPSVfwi.c \
	  assemble_gradPSV_exact.c \
	  elastic_psv_born.c \
	  elastic_psv_born_mpi.c \
	  elastic_psv_migration_mpi.c \
	  elastic_psv_migration.c \
	  elastic_psv_migration_mode2.c \
	  elastic_psv_image_conditioning.c \
	  elastic_psv_lsrtm.c \
	  elastic_psv_lsrtm_mpi.c \
	  elastic_psv_rfwi.c \
	  visco_psv_checkpoint.c \
	  visco_psv_exact_gradient.c \
	  visco_psv_exact_surface.c \
	  visco_psv_exact_data_selection.c \
	  visco_psv_exact_stf.c \
	  visco_psv_exact_fwi.c \
	  visco_psv_exact_direction.c \
	  visco_psv_exact_lbfgs.c \
	  visco_psv_exact_bounds.c \
	  visco_psv_exact_linesearch.c \
	  visco_psv_exact_opt_tools.c \
	  ass_gradPSV.c \
	  calc_mat_change_test_PSV.c \
	  calc_res_PSV.c \
	  dealloc_PSV.c \
	  exchange_s_PSV.c \
	  exchange_v_PSV.c \
	  extract_LBFGS_PSV.c \
	  extract_PCG_PSV.c \
	  FD_PSV.c \
	  FWI_PSV.c \
	  grad_obj_psv.c \
	  matcopy_PSV.c \
	  matcopy_elastic_PSV.c \
	  mem_fwiPSV.c \
	  mem_PSV.c \
	  $(MODEL) \
	  $(MODEL_EL) \
	  model_freq_out_PSV.c \
	  model_it_out_PSV.c \
	  obj_psv.c \
	  outseis_PSVfor.c \
	  outseis_PSVres.c \
	  physics_PSV.c \
	  precond_PSV.c \
	  prepare_update_s_visc_PSV.c \
	  psv.c \
	  readmod_elastic_PSV.c \
	  readmod_visc_PSV.c \
	  psv_fluid_contact.c \
	  psv_topo_c1.c \
	  psv_topo_c1_adjoint.c \
	  psv_topo_c1_fwi.c \
	  psv_topo_c1_sbp.c \
	  psv_topo_c1_select.c \
	  psv_topo_c1_setup.c \
	  psv_topo_c1_step.c \
	  RTM_PSV.c \
	  RTM_PSV_out.c \
	  RTM_PSV_out_shot.c \
	  step_length_est_psv.c \
	  stf_psv.c \
	  store_LBFGS_PSV.c \
	  store_PCG_PSV.c \
	  surface_visc_PML_PSV.c \
	  surface_elastic_PML_PSV.c \
	  update_s_elastic_PML_PSV.c \
	  update_s_visc_PML_PSV.c \
	  update_v_PML_PSV.c \
	  zero_denise_elast_PSV.c \
	  zero_denise_visc_PSV.c

# add VTI source files
DENISE += alloc_matVTI.c \
	  ass_gradVTI.c \
	  checkfd_ssg_VTI.c \
	  FD_VTI.c \
	  grad_obj_VTI.c \
	  matcopy_elastic_VTI.c \
	  $(MODEL_VTI) \
	  physics_VTI.c \
	  readmod_elastic_VTI.c \
	  RTM_VTI.c \
	  seismo_ssg_VTI.c \
	  snap_ssg_VTI.c \
	  update_s_elastic_PML_VTI.c \
	  VTI.c

# add TTI source files
DENISE += alloc_matTTI.c \
	  checkfd_ssg_TTI.c \
	  FD_TTI.c \
          grad_obj_TTI.c \
	  $(MODEL_TTI) \
	  physics_TTI.c \
	  readmod_elastic_TTI.c \
	  rot_el_tensor_TTI.c \
	  RTM_TTI.c \
	  update_s_elastic_PML_TTI.c \
	  TTI.c

# add AC source files
DENISE += ac.c \
	  alloc_AC.c \
	  alloc_fwiAC.c \
	  alloc_matAC.c \
	  ass_gradAC.c \
	  calc_mat_change_test_AC.c \
	  checkfd_acoustic.c \
	  dealloc_AC.c \
	  exchange_p_AC.c \
	  exchange_v_AC.c \
	  extract_LBFGS_AC.c \
	  extract_PCG_AC.c \
	  FD_AC.c \
	  FWI_AC.c \
	  grad_obj_ac.c \
	  matcopy_acoustic_AC.c \
	  mem_fwiAC.c \
	  $(MODEL_AC) \
	  model_freq_out_AC.c \
	  model_it_out_AC.c \
	  obj_ac.c \
	  physics_AC.c \
	  precond_AC.c \
	  psource_AC.c \
	  readmod_AC.c \
	  RTM_AC.c \
	  RTM_AC_out.c \
	  RTM_AC_out_shot.c \
	  seismo_AC.c \
	  snap_AC.c \
	  step_length_est_ac.c \
	  stf_ac.c \
	  store_LBFGS_AC.c \
	  store_PCG_AC.c \
	  surface_acoustic_PML_AC.c \
	  update_s_acoustic_PML_AC.c \
	  update_v_PML_AC.c \
	  zero_denise_acoustic_AC.c

# add SH source files
DENISE += alloc_fwiSH.c \
	  sh_backend.c \
	  assemble_gradSH_exact.c \
	  alloc_matSH.c \
	  alloc_seisSH.c \
	  alloc_seisSHfull.c \
	  alloc_seisSHfwi.c \
	  alloc_SH.c \
	  ass_gradSH.c \
	  ass_gradSH_visc.c \
	  apply_inv_hessSH.c \
	  av_mu_SH.c \
	  init_grad_coeff.c \
	  inv_rho_SH.c \
	  calc_mat_change_test_SH.c \
	  calc_mat_change_test_SH_visc.c \
	  calc_res_SH.c \
	  checkfd_elast_SH.c \
	  checkfd_visc_SH.c \
	  dealloc_SH.c \
	  eprecond_SH.c \
	  exchange_s_SH.c \
	  exchange_s_SH_adjoint.c \
	  exchange_v_SH.c \
	  exchange_v_SH_adjoint.c \
	  extract_LBFGS_SH.c \
	  extract_LBFGS_SH_visc.c \
	  extract_PCG_SH.c \
	  extract_PCG_SH_visc.c \
	  FD_SH.c \
	  FD_grad_SH.c \
	  FWI_SH.c \
	  FWI_SH_visc.c \
	  grad_obj_sh.c \
	  grad_obj_sh_visc.c \
	  grad_obj_sh_visc_exact.c \
	  grad_obj_sh_visc_exact_shot.c \
	  obj_sh_visc_exact.c \
	  obj_sh_visc_exact_shot.c \
	  obj_sh_visc_exact_trial.c \
	  visco_sh_exact_optimizer_boundary.c \
	  visco_sh_exact_step_scaling.c \
	  visco_sh_exact_precond.c \
	  visco_sh_exact_update_mask.c \
	  visco_sh_exact_precond_topo.c \
	  visco_sh_exact_shot_groups.c \
	  visco_sh_exact_lbfgs.c \
	  visco_sh_exact_spatfilter.c \
	  visco_sh_exact_data_operators.c \
	  visco_sh_exact_windows.c \
	  visco_sh_exact_stf.c \
	  visco_sh_exact_stf_shot.c \
	  visco_sh_exact_trial_state.c \
	  visco_sh_exact_material_preparation.c \
	  step_length_est_sh_visc_exact.c \
	  visco_sh_exact_bounds.c \
	  step_length_est_sh_visc_exact_bounds.c \
	  matcopy_elastic_SH.c \
	  matcopy_SH.c \
	  matcopy_SH_adjoint.c \
	  mem_SH.c \
	  model_freq_out_SH.c \
	  model_freq_out_SH_visc.c \
	  model_it_out_SH.c \
	  model_it_out_SH_visc.c \
	  obj_sh.c \
	  outseis_SHfor.c \
	  outseis_SHres.c \
	  physics_SH.c \
	  PML_pro_SH.c \
	  precond_SH.c \
	  prepare_update_s_visc_SH.c \
	  readmod_elastic_SH.c \
	  readmod_visc_SH.c \
	  RTM_SH_out_shot.c \
	  saveseis_glob_SH.c \
	  sh.c \
	  sh_visc.c \
	  sh_topo_fs.c \
	  surface_elastic_SH.c \
	  surface_elastic_SH_adjoint.c \
          step_length_est_sh.c \
	  stf_sh.c \
	  store_LBFGS_SH.c \
	  store_LBFGS_SH_visc.c \
	  store_PCG_SH.c \
	  store_PCG_SH_visc.c \
          store_pseudo_hess_SH.c \
	  update_s_elastic_PML_SH.c \
	  update_s_visc_PML_SH.c \
	  update_s_visc_PML_SH_adjoint.c \
	  update_v_PML_SH.c \
	  update_v_PML_SH_adjoint.c \
	  visco_sh_full_state_adjoint_step.c \
	  visco_sh_gsls_vjp.c \
	  visco_sh_material_vjp.c \
	  visco_sh_material_observable.c \
	  visco_sh_material_gradient_assembly.c \
	  visco_sh_material_timestep_vjp.c \
	  visco_sh_reverse_time_adjoint.c \
	  visco_sh_reverse_time_material_gradient.c \
	  zero_denise_elast_SH.c \
	  zero_denise_visc_SH.c

SNAPMERGE_OBJ = $(SNAPMERGE_SCR:.c=.o)
DENISE_OBJ = $(DENISE:.c=.o)      
M9_CUDA_BUILD_DIR ?= .cuda/m9
CUDA_DENISE_OBJ = $(filter-out psv.o elastic_psv_migration_mode2.o sh_backend.o,$(DENISE_OBJ)) \
	$(CUDA_SH_BACKEND_OBJ) $(CUDA_SH_OBJ) \
	$(CUDA_PSV_SOLVER_OBJ) $(CUDA_PSV_DISPATCH_OBJ) $(CUDA_PSV_EXACT_FWI_OBJ) \
	$(CUDA_BACKEND_OBJ) $(CUDA_PSV_OBJ) $(CUDA_BUILD_DIR)/m9_mode2.o \
	$(M9_CUDA_BUILD_DIR)/migration.o $(M9_CUDA_BUILD_DIR)/forward.o $(M9_CUDA_BUILD_DIR)/host.o \
	$(M9_CUDA_BUILD_DIR)/lsrtm.o
CUDA_FORWARD_LINK_OBJ = $(filter-out denise.o psv.o,$(DENISE_OBJ)) \
	$(CUDA_PSV_SOLVER_OBJ) $(CUDA_PSV_DISPATCH_OBJ) $(CUDA_PSV_EXACT_FWI_OBJ) \
	$(CUDA_BACKEND_OBJ) $(CUDA_PSV_OBJ) $(CUDA_FORWARD_HARNESS_OBJ)

snapmerge:	$(SNAPMERGE_OBJ)
	$(CC) $(SFLAGS) $(SNAPMERGE_OBJ) -o ../bin/snapmerge $(LFLAGS)

denise:		$(DENISE_OBJ)
	$(CC) $(SFLAGS) $(DENISE_OBJ) -o $(EXEC)/denise $(LFLAGS)

# Program state for result files. The default is fixed, so the same source
# gives the same binary on every build path and a docs-only commit does not
# change it; evidence runs pass make DENISE_REVISION=<commit> and record the
# binary hash. The stamp is rewritten only when the value changes.
DENISE_REVISION ?= unknown
.PHONY: denise_revision_force
denise_revision_force:
.denise_revision: denise_revision_force
	@echo '$(DENISE_REVISION)' | cmp -s - $@ || echo '$(DENISE_REVISION)' > $@
denise_revision.o: denise_revision.c ../include/denise_revision.h .denise_revision
	$(CC) $(CFLAGS) -DDENISE_REVISION='"$(DENISE_REVISION)"' -c $< $(IFLAGS)

.PHONY: cuda_foundation cuda_psv_fd4_l1 denise_cuda cuda_psv_forward cuda_clean

cuda_foundation: $(CUDA_FOUNDATION_BIN)

cuda_psv_fd4_l1: $(CUDA_PSV_BIN)

denise_cuda: $(CUDA_DENISE_BIN)

cuda_psv_forward: $(CUDA_FORWARD_BIN)

$(CUDA_BUILD_DIR):
	mkdir -p $(CUDA_BUILD_DIR)

$(CUDA_BACKEND_OBJ): CUDA/denise_cuda_backend.cu ../include/denise_cuda_backend.h | $(CUDA_BUILD_DIR)
	@test -n "$(strip $(CUDA_ARCHS))" || { echo "CUDA_ARCHS must not be empty"; exit 2; }
	$(NVCC) $(CUDA_CXXFLAGS) $(CUDA_GENCODE) -I./../include -c $< -o $@

$(CUDA_HARNESS_OBJ): ../tests/utilities/cuda_foundation_harness.c ../include/denise_cuda_backend.h | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 $(IFLAGS) -c $< -o $@

$(CUDA_UTIL_OBJ): util.c | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 $(IFLAGS) -c $< -o $@

$(CUDA_FOUNDATION_BIN): $(CUDA_BACKEND_OBJ) $(CUDA_HARNESS_OBJ) $(CUDA_UTIL_OBJ)
	$(NVCC) $(CUDA_CXXFLAGS) $(CUDA_GENCODE) -cudart shared $^ $(MPI_LINK_FLAGS) -lm -o $@

.PHONY: cuda_psv_link_config_force
cuda_psv_link_config_force:

# An existing alternate object can be older than the selected binary.
# Update only on option changes, so switching back still forces a relink.
$(CUDA_PSV_LINK_CONFIG): cuda_psv_link_config_force | $(CUDA_BUILD_DIR)
	@printf '%s\n' '$(CUDA_PSV_FMAD)' > $@.tmp
	@cmp -s $@.tmp $@ || cp $@.tmp $@
	@rm -f $@.tmp

$(CUDA_PSV_OBJ): CUDA/psv_fd4_l1.cu ../include/denise_cuda_psv.h ../include/denise_cuda_psv_forward.h ../include/denise_cuda_backend.h | $(CUDA_BUILD_DIR)
	$(NVCC) $(CUDA_CXXFLAGS) $(CUDA_GENCODE) --fmad=$(CUDA_PSV_FMAD) -I./../include -c $< -o $@

$(CUDA_PSV_HARNESS_OBJ): ../tests/utilities/cuda_psv_fd4_l1_harness.c ../include/denise_cuda_psv.h | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 $(IFLAGS) -c $< -o $@

$(CUDA_PSV_DISPATCH_OBJ): PSV/psv_cuda_dispatch.c ../include/denise_cuda_psv_dispatch.h ../include/denise_cuda_psv_forward.h | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 $(IFLAGS) -c $< -o $@

$(CUDA_PSV_EXACT_FWI_OBJ): PSV/psv_cuda_exact_fwi.c ../include/denise_cuda_psv_exact_fwi.h ../include/denise_cuda_psv_forward.h | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 $(IFLAGS) -c $< -o $@

$(CUDA_SH_OBJ): CUDA/sh_visc_exact.cu ../include/denise_cuda_sh.h | $(CUDA_BUILD_DIR)
	$(NVCC) $(CUDA_CXXFLAGS) $(CUDA_GENCODE) --fmad=false -I./../include -c $< -o $@

$(CUDA_SH_BACKEND_OBJ): SH/sh_backend.c ../include/denise_cuda_sh.h ../include/fd.h | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -DDENISE_ENABLE_CUDA_SH $(IFLAGS) -c $< -o $@

$(CUDA_PSV_SOLVER_OBJ): PSV/psv.c ../include/denise_cuda_psv_dispatch.h | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 -DDENISE_ENABLE_CUDA_PSV $(IFLAGS) -c $< -o $@

$(CUDA_FORWARD_HARNESS_OBJ): ../tests/utilities/cuda_psv_forward_harness.c ../include/denise_cuda_psv_dispatch.h ../include/denise_cuda_psv_forward.h | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 $(IFLAGS) -c $< -o $@

$(CUDA_BUILD_DIR)/update_v_PML_PSV.o: PSV/update_v_PML_PSV.c | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 $(IFLAGS) -c $< -o $@

$(CUDA_BUILD_DIR)/update_s_visc_PML_PSV.o: PSV/update_s_visc_PML_PSV.c | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 $(IFLAGS) -c $< -o $@

$(CUDA_BUILD_DIR)/prepare_update_s_visc_PSV.o: PSV/prepare_update_s_visc_PSV.c | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 $(IFLAGS) -c $< -o $@

$(CUDA_PSV_BIN): $(CUDA_BACKEND_OBJ) $(CUDA_PSV_OBJ) $(CUDA_PSV_HARNESS_OBJ) $(CUDA_UTIL_OBJ) $(CUDA_PSV_CPU_OBJ) $(CUDA_PSV_LINK_CONFIG)
	$(NVCC) $(CUDA_CXXFLAGS) $(CUDA_GENCODE) -cudart shared $(filter-out $(CUDA_PSV_LINK_CONFIG),$^) $(MPI_LINK_FLAGS) -lm -o $@

$(CUDA_DENISE_BIN): $(CUDA_DENISE_OBJ) $(CUDA_PSV_LINK_CONFIG)
	$(NVCC) $(CUDA_CXXFLAGS) $(CUDA_GENCODE) -cudart shared $(SFLAGS) $(filter-out $(CUDA_PSV_LINK_CONFIG),$^) $(MPI_LINK_FLAGS) $(LFLAGS) -o $@

$(CUDA_FORWARD_BIN): $(CUDA_FORWARD_LINK_OBJ) $(CUDA_PSV_LINK_CONFIG)
	$(NVCC) $(CUDA_CXXFLAGS) $(CUDA_GENCODE) -cudart shared $(SFLAGS) $(filter-out $(CUDA_PSV_LINK_CONFIG),$^) $(MPI_LINK_FLAGS) $(LFLAGS) -o $@

cuda_clean:
	rm -rf $(CUDA_BUILD_DIR)
	rm -f $(CUDA_FOUNDATION_BIN) $(CUDA_PSV_BIN) $(CUDA_DENISE_BIN) $(CUDA_FORWARD_BIN)

clean:
	find . -name "*.o" -exec rm {} \; 
	find . -name "*.c%" -exec rm {} \;
	find . -name "*.bck" -exec rm {} \;
	rm $(EXEC)/denise 


# Isolated M9 elastic internal verification ABI; never a dependency of denise.
M9_CUDA_BUILD_DIR ?= .cuda/m9
M9_CUDA_FLAGS ?= -O2 -std=c++14
M9_HOST_FLAGS ?= -O2 -std=c99 -Wall -Wextra -Werror -pedantic -fPIC -fvisibility=hidden
.PHONY: cuda_m9_elastic_psv cuda_m9_elastic_psv_nofma
cuda_m9_elastic_psv: $(M9_CUDA_BUILD_DIR)/libdenise_m9_cuda.so
cuda_m9_elastic_psv_nofma: $(M9_CUDA_BUILD_DIR)/libdenise_m9_cuda_nofma.so
.PHONY: cuda_m9_free_surface_born cuda_m9_free_surface_born_nofma
# Additive M9e-2 names for the same isolated backend; CPU denise has no edge.
cuda_m9_free_surface_born: cuda_m9_elastic_psv
cuda_m9_free_surface_born_nofma: cuda_m9_elastic_psv_nofma
$(M9_CUDA_BUILD_DIR):
	mkdir -p $@
$(M9_CUDA_BUILD_DIR)/host.o: CUDA/m9_elastic_host.c CUDA/m9_elastic_host.h PSV/elastic_psv_born.c ../include/denise_elastic_psv_born.h | $(M9_CUDA_BUILD_DIR)
	$(CC) $(M9_HOST_FLAGS) -I../include -c $< -o $@
M9_REPLAY_HEADERS = CUDA/m9_elastic_replay.cuh CUDA/m9_elastic_replay_layout.h CUDA/m9_elastic_illumination.cuh
$(M9_CUDA_BUILD_DIR)/host.o: PSV/elastic_psv_migration.c ../include/denise_elastic_psv_migration.h PSV/elastic_psv_illumination_accumulate.h
$(CUDA_BUILD_DIR)/m9_mode2.o: PSV/elastic_psv_migration_mode2.c ../include/denise_cuda_m9_migration.h | $(CUDA_BUILD_DIR)
	$(CC) $(CFLAGS) -std=c99 -DDENISE_ENABLE_CUDA_M9_MODE2 $(IFLAGS) -c $< -o $@
$(M9_CUDA_BUILD_DIR)/migration.o: CUDA/m9_elastic_migration.c CUDA/m9_elastic_host.h ../include/denise_cuda_m9_elastic.h ../include/denise_cuda_m9_migration.h | $(M9_CUDA_BUILD_DIR)
	$(CC) $(filter-out -fvisibility=hidden,$(M9_HOST_FLAGS)) -I../include -c $< -o $@
$(M9_CUDA_BUILD_DIR)/lsrtm.o: CUDA/m9_elastic_lsrtm.c ../include/denise_cuda_m9_lsrtm.h ../include/denise_elastic_psv_lsrtm.h ../include/denise_cuda_m9_elastic.h | $(M9_CUDA_BUILD_DIR)
	$(CC) $(filter-out -fvisibility=hidden,$(M9_HOST_FLAGS)) -I../include -c $< -o $@
$(M9_CUDA_BUILD_DIR)/forward.o: CUDA/m9_elastic_forward.cu CUDA/m9_elastic_adjoint.cuh $(M9_REPLAY_HEADERS) CUDA/m9_elastic_host.h ../include/denise_cuda_m9_elastic.h | $(M9_CUDA_BUILD_DIR)
	$(NVCC) $(M9_CUDA_FLAGS) $(CUDA_GENCODE) -I../include -c $< -o $@
$(M9_CUDA_BUILD_DIR)/libdenise_m9_cuda.so: CUDA/m9_elastic_forward.cu CUDA/m9_elastic_adjoint.cuh $(M9_REPLAY_HEADERS) CUDA/m9_elastic_host.h ../include/denise_cuda_m9_elastic.h $(M9_CUDA_BUILD_DIR)/host.o $(M9_CUDA_BUILD_DIR)/migration.o
	$(NVCC) $(M9_CUDA_FLAGS) $(CUDA_GENCODE) -Xcompiler -fPIC -I../include -shared $< $(M9_CUDA_BUILD_DIR)/host.o $(M9_CUDA_BUILD_DIR)/migration.o -o $@
$(M9_CUDA_BUILD_DIR)/libdenise_m9_cuda_nofma.so: CUDA/m9_elastic_forward.cu CUDA/m9_elastic_adjoint.cuh $(M9_REPLAY_HEADERS) CUDA/m9_elastic_host.h ../include/denise_cuda_m9_elastic.h $(M9_CUDA_BUILD_DIR)/host.o $(M9_CUDA_BUILD_DIR)/migration.o
	$(NVCC) $(M9_CUDA_FLAGS) --fmad=false $(CUDA_GENCODE) -Xcompiler -fPIC -I../include -shared $< $(M9_CUDA_BUILD_DIR)/host.o $(M9_CUDA_BUILD_DIR)/migration.o -o $@
