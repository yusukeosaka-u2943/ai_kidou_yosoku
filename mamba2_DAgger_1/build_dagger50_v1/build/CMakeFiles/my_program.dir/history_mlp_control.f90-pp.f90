# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/build_dagger50_v1/src/history_mlp_control.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/build_dagger50_v1/src/history_mlp_control.f90"
module history_mlp_control
  implicit none
  private
  public :: history_mlp_enabled, history_mlp_scale, history_mlp_last_rho, history_mlp_last_effective, history_mlp_read_environment
  public :: history_mlp_features
  real(8), save :: history_mlp_features(12) = 0d0
  logical, save :: history_mlp_enabled = .false.
  real(8), save :: history_mlp_scale = 1.0d0, history_mlp_last_rho = 0.0d0, history_mlp_last_effective = 0.0d0
contains
  subroutine history_mlp_read_environment()
    character(len=32) :: value
    integer :: status
    call get_environment_variable('HISTORY_MLP_SERVER', value, status=status)
    history_mlp_enabled = status == 0 .and. trim(value) == '1'
  end subroutine history_mlp_read_environment
end module history_mlp_control
