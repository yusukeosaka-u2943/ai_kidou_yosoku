! Physics, SI adapter, TCG/GCRF, DOP853 tolerances and per-second restarts unchanged.
! BLOCK batches communication only: each second uses a freshly initialized solver.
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
  subroutine advance_fresh(state, t0, t1)
    real(wp), intent(inout) :: state(6)
    real(wp), intent(in) :: t0, t1
    type(dop853_class) :: solver
    real(wp) :: time, derivative(6), rtol(6), atol(6)
    integer :: idid
    logical :: status_ok
    ! Fresh integrator instance for every original one-second interval, including
    ! a candidate replay. No RK work arrays/step-size/FSAL state cross candidates.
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
    ! Preserve the original endpoint RHS/density query, not the last RK stage.
    call rhs_GCRF_TCG(solver, t1, state, derivative)
    call solver%destroy()
    if (.not. all(ieee_is_finite(state))) error stop 'HISTORY_MLP nonfinite propagated state'
    if (.not. ieee_is_finite(history_mlp_last_rho)) error stop 'HISTORY_MLP nonfinite DTM density'
    if (.not. ieee_is_finite(history_mlp_last_effective)) error stop 'HISTORY_MLP nonfinite effective density'
  end subroutine advance_fresh

  subroutine run_history_mlp_server(initial_state, total_seconds)
    real(8), intent(in) :: initial_state(6), total_seconds
    character(len=4096) :: line
    real(wp) :: state(6), t0, t1, scale, sample_t
    integer :: ios, step, count
    logical :: feature_query, block_query

    if (.not. all(ieee_is_finite(initial_state))) error stop 'HISTORY_MLP invalid initial state'
    if (.not. ieee_is_finite(total_seconds) .or. total_seconds <= 0d0) error stop 'HISTORY_MLP invalid total duration'
    write(output_unit, '(a,7(1x,es25.16e3))') 'HISTORY_MLP_READY', initial_state, total_seconds
    ! Machine-checked capability: protocol version, sample interval, control span.
    write(output_unit, '(a,3(1x,i0))') 'HISTORY_MLP_BLOCK_READY', 2, 1, 50
    flush(output_unit)
    do
      read(input_unit, '(a)', iostat=ios) line
      if (ios < 0) exit
      if (ios /= 0) error stop 'HISTORY_MLP stdin read failed'
      line = adjustl(line)
      if (trim(line) == 'QUIT') exit
      feature_query = index(line, 'FEATURES ') == 1
      block_query = index(line, 'BLOCK ') == 1
      if (feature_query) line = line(10:)
      if (block_query) line = line(7:)
      history_mlp_features = ieee_value(0d0, ieee_quiet_nan)
      read(line, *, iostat=ios) t0, t1, scale, state
      if (ios /= 0) error stop 'HISTORY_MLP expected t0 t1 S rx ry rz vx vy vz'
      if (.not. ieee_is_finite(t0) .or. .not. ieee_is_finite(t1) .or. &
          .not. ieee_is_finite(scale) .or. .not. all(ieee_is_finite(state))) error stop 'HISTORY_MLP nonfinite command'
      if (t0 < 0d0 .or. t1 < t0 .or. t1 > total_seconds + 1d-7) &
        error stop 'HISTORY_MLP command time outside initialized epoch range'
      if (norm2(state(1:3)) <= 0d0) error stop 'HISTORY_MLP position norm must be positive'
      if (feature_query .and. t0 /= t1) error stop 'FEATURES must query exactly one current state/time'
      history_mlp_scale = scale
      history_mlp_last_rho = 0d0
      history_mlp_last_effective = 0d0
      if (block_query) then
        if (abs(t0-anint(t0)) > 1d-9 .or. abs(t1-anint(t1)) > 1d-9) &
          error stop 'BLOCK requires integer TCG endpoints'
        if (t1-t0 /= 50d0) error stop 'BLOCK requires exactly fifty seconds'
        count = 50
        do step = 1, count
          sample_t = t0 + real(step, wp)
          call advance_fresh(state, sample_t-1._wp, sample_t)
          write(output_unit, '(a,7(1x,es25.16e3))') 'HISTORY_MLP_SAMPLE', sample_t, state
        end do
      else
        call advance_fresh(state, t0, t1)
      end if
      if (feature_query) then
        if (.not. all(ieee_is_finite(history_mlp_features))) error stop 'missing DTM feature protocol'
        write(output_unit, '(a,14(1x,es25.16e3))') 'HISTORY_MLP_FEATURES', t1, history_mlp_last_rho, history_mlp_features
      else
        write(output_unit, '(a,10(1x,es25.16e3))') 'HISTORY_MLP_RESULT', &
          t1, state, history_mlp_last_rho, history_mlp_last_effective, history_mlp_scale
      end if
      flush(output_unit)
    end do
  end subroutine run_history_mlp_server
end module history_mlp_server
