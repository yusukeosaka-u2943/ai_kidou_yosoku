# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/mod_sub_convert_UT1_to_yeardaysec.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/mod_sub_convert_UT1_to_yeardaysec.f90"
module mod_sub_convert_UT1_to_yeardaysec

    ! use mod_sofa
    ! use mod_keisan_day
    
    !use spice_interfaces!spiceは使わない。

    implicit none
    
contains
    
    !> 入力のut1に対して、yyydddの形での年月iydと、その日の中での
    !> ut1での経過秒数sec_of_day_ut1を返す。
    !> 入力のUT1(JD形式)に対して、HWM/MSISが必要とする形式の変数を返す。
    !> in_ut11, in_ut12: UT1のユリウス日（2部形式）
    !> day_of_year: 年初からの経過日数 (1.0 - 366.0) ※MSIS用
    !> iyd: 年と日 (YYDDD または YYYDDD) ※HWM用
    !> sec_of_day_ut1: その日の0時からの経過秒数 (0.0 - 86399.99...)
    !> 出力もすべてUT1の単位。
    subroutine sub_convert_UT1_to_yeardaysec(in_ut11, in_ut12, day_of_year, iyd, sec_of_day_ut1)
        use mod_sofa, only : iau_jd2cal
        use mod_keisan_day, only : calculate_doy
        
        ! 引数
        real(8), intent(in)  :: in_ut11, in_ut12
        integer, intent(out) :: day_of_year
        integer, intent(out) :: iyd
        real(8), intent(out) :: sec_of_day_ut1
        
        ! ローカル変数（SOFA用）
        integer :: iy, im, id, ierr
        real(8) :: f
        
        ! 1. SOFAの iau_jd2cal を使用して、年月日と「日の端数」に分解する
        ! j はステータス（0なら正常）
        call iau_jd2cal(in_ut11, in_ut12, iy, im, id, f, ierr)
        if(ierr /= 0)then
            write(*,*) "error iau_jd2cal, ierr=",ierr
            write(*,*) "UT1=", in_ut11,in_ut12
            error stop
        end if

        ! 2. 日の端数 f (0.0 <= f < 1.0) から、秒数を計算
        ! UT1ベースなので、常に1日は86400秒として扱う（LODの変動は角速度側で吸収するため）
        sec_of_day_ut1 = f * 86400.0d0
        
        ! 3. 以前のサブルーチン calculate_doy を利用して年初からの日数を取得
        call calculate_doy(iy, im, id, day_of_year)
        
        ! 4. HWM14用の iyd (YYYDDD) 形式を作成
        ! HWM14内部では、1900年からの年数を使っている（2026年なら 126）
        ! 例: 2026年 95日目 -> 126095
        iyd = (iy - 1900) * 1000 + day_of_year
        
    end subroutine sub_convert_UT1_to_yeardaysec


end module mod_sub_convert_UT1_to_yeardaysec

