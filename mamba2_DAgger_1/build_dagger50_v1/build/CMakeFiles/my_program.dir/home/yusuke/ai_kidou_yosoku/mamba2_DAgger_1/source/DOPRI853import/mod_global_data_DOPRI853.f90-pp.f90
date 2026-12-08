# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/DOPRI853import/mod_global_data_DOPRI853.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/DOPRI853import/mod_global_data_DOPRI853.f90"
!> もとはglobal_data.f90。統合用に名前を変更した。DOPRI853のものであることが分かるように。
!> test2_DOPRI853_fileout.f90のサブルーチンを別ファイルにする。
!> そのうち、これは共通の定数定義部分。
module global_data_DOPRI853
    use dop853_module, only: wp => dop853_wp
    implicit none
    save ! モジュール内の変数の値を保持する設定

    real(wp) :: t_out_next
    !real(wp), parameter :: dt_out = 1.0_wp
    integer, parameter :: int_num_rv = 6
    !real(wp),parameter  :: time_calc_end = 1000.0_wp!何秒後に計算を終えるか。
    !計算を実行する時間の範囲を与える。定義がTCGであることを明記20260410。
    real(wp) :: keisan_kikan_sec_TCG!=10000.0d0


end module global_data_DOPRI853
