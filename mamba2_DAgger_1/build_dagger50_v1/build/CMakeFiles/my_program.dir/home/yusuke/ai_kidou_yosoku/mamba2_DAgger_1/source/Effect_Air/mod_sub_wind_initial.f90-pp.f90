# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/mod_sub_wind_initial.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/mod_sub_wind_initial.f90"
!> test_rt_to_rho_v.f90から、計算開始時に一度だけ実行しておけばいい関数を
!> 抽出してサブルーチン化しておく。また、メインプログラムから直接read_csv_dayを呼ぶのではなく、
!> ここで作るcall_read_csv_dayを経由する。そうすることで、メインプログラムに
!> 空気抵抗の計算で作ったモジュールを読み込ませることを減らす。
!> その方が本当にプログラムが見やすいかは分からんけど。
module mod_sub_air_initial

    use mod_rt_to_air_rho_v
    use msis_init!msisinitをここで実行しておくため。
    !use teisuu_air !my_switchesをこのモジュールに移動した。teisuuは地球重力のと名前被りのため
    !こっちのは_airをつけた。

    use msis_constants


    implicit none
    
contains

!> 空気抵抗の計算でパラメーターの読み込みなど一度だけ実行しておけばいいサブルーチン二つ。
subroutine sub_air_initial_inithwm_msisinit()
use teisuu_EG, only : my_switches
   !hwm14を実行する前の初期化inithwmは、一度だけしておけばよい。
    !つまりhwm14を実行するたびに行う必要はない。
    !そこで、サブルーチンcalc_rt_to_rho_vを呼ぶ前にメインプログラムで実行しておく。
    external inithwm!このサブルーチンをモジュールにするのができなかったので。

    call inithwm()
    

    !my_switches = 1.0       ! 全て ON（Daily Ap モード）にする
    !my_switches(9) = -1.0   ! 9番目だけ -1.0（Storm-time ap モード）にする
    ! 引数キーワードを使って呼び出す
    !msisinitも、メインプログラムで一度だけ実行しておけばよい。
    call msisinit(parmpath='',parmfile='msis21.parm',switch_legacy=my_switches)
    !parmpath=''はカレントディレクトリ。通常はbuildのexeがある場所。なので、
    !msis21.parmをそこにコピーするようにする。CMakeLists.txtの該当箇所を統合版にもコピー。



end subroutine sub_air_initial_inithwm_msisinit
  


end module mod_sub_air_initial


