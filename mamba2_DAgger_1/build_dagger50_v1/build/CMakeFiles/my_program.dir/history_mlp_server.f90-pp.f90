# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/build_dagger50_v1/src/history_mlp_server.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/build_dagger50_v1/src/history_mlp_server.f90"
! This driver preserves the original epoch, force routine, units and DOP853 tolerances.
module history_mlp_server
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, error_unit
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use history_mlp_control, only: history_mlp_scale, history_mlp_last_rho, history_mlp_last_effective, history_mlp_features
  use dop853_module, only: dop853_class, wp => dop853_wp
  use def_force_dxdt_GCRF_TCG, only: rhs_GCRF_TCG
  implicit none
  private
  public :: run_history_mlp_server
contains
  subroutine run_history_mlp_server(initial_state, total_seconds)
    real(8), intent(in) :: initial_state(6), total_seconds
    type(dop853_class) :: solver
    character(len=4096) :: line
    real(wp) :: state(6), derivative(6), t0, t1, time, scale, rtol(6), atol(6)
    integer :: ios, idid
    logical :: status_ok, feature_query

    if (.not. all(ieee_is_finite(initial_state))) error stop 'HISTORY_MLP invalid initial state'
    if (.not. ieee_is_finite(total_seconds) .or. total_seconds <= 0d0) &
      error stop 'HISTORY_MLP invalid total duration'
    write(output_unit, '(a,7(1x,es25.16e3))') 'HISTORY_MLP_READY', initial_state, total_seconds
    flush(output_unit)
    do
      read(input_unit, '(a)', iostat=ios) line
      if (ios < 0) exit
      if (ios /= 0) error stop 'HISTORY_MLP stdin read failed'
      if (trim(adjustl(line)) == 'QUIT') exit
      feature_query = index(trim(adjustl(line)), 'FEATURES ') == 1
      if (feature_query) line = line(10:)
      history_mlp_features = ieee_value(0d0, ieee_quiet_nan)
      read(line, *, iostat=ios) t0, t1, scale, state
      if (ios /= 0) error stop 'HISTORY_MLP expected t0 t1 S rx ry rz vx vy vz'
      if (.not. ieee_is_finite(t0) .or. .not. ieee_is_finite(t1) .or. &
          .not. ieee_is_finite(scale) .or. .not. all(ieee_is_finite(state))) &
        error stop 'HISTORY_MLP nonfinite command'
      if (t0 < 0d0 .or. t1 < t0 .or. t1 > total_seconds + 1d-7) &
        error stop 'HISTORY_MLP command time outside initialized epoch range'
      if (norm2(state(1:3)) <= 0d0) error stop 'HISTORY_MLP position norm must be positive'
      history_mlp_scale = scale
      history_mlp_last_rho = 0d0
      history_mlp_last_effective = 0d0
      rtol = 1.0e-10_wp
      atol = 1.0e-10_wp
      call solver%initialize(6, fcn=rhs_GCRF_TCG, status_ok=status_ok)
      if (.not. status_ok) error stop 'HISTORY_MLP DOP853 initialization failed'
      time = t0
      if (t1 > t0) then
        call solver%integrate(time, state, t1, rtol, atol, 0, idid)
        if (idid < 0) error stop 'HISTORY_MLP DOP853 integration failed'
        if (abs(time-t1) > 1d-7) error stop 'HISTORY_MLP DOP853 did not reach requested endpoint'
      end if
      ! Evaluate exactly at the returned state: the last RK stage is not a density query.
      call rhs_GCRF_TCG(solver, t1, state, derivative)
      call solver%destroy()
      if (.not. all(ieee_is_finite(state))) error stop 'HISTORY_MLP nonfinite propagated state'
      if (.not. ieee_is_finite(history_mlp_last_rho)) error stop 'HISTORY_MLP nonfinite DTM density'
      if (.not. ieee_is_finite(history_mlp_last_effective)) &
        error stop 'HISTORY_MLP nonfinite effective density'
      if (feature_query) then
        if (t0 /= t1) error stop 'FEATURES must query exactly one current state/time'
        if (.not. all(ieee_is_finite(history_mlp_features))) error stop 'missing DTM feature protocol'
        write(output_unit, '(a,14(1x,es25.16e3))') 'HISTORY_MLP_FEATURES', &
          t1, history_mlp_last_rho, history_mlp_features
      else
        write(output_unit, '(a,10(1x,es25.16e3))') 'HISTORY_MLP_RESULT', &
          t1, state, history_mlp_last_rho, history_mlp_last_effective, history_mlp_scale
      end if
      flush(output_unit)
    end do
  end subroutine run_history_mlp_server
end module history_mlp_server
