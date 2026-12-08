# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/SolarWind_GeoMag/keisan_day.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/SolarWind_GeoMag/keisan_day.f90"
module mod_keisan_day
    implicit none
    
contains
    !> y年m月d日が、その年の何dayinyear日目かを返すサブルーチン。
    !> geminiの出力ほぼそのまま。
    pure subroutine calculate_doy(in_year, in_month, in_day, dayinyear)
        integer, intent(in)  :: in_year, in_month, in_day
        integer, intent(out) :: dayinyear
        integer :: days_in_month(1:12)
        integer :: int_month

        days_in_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

        ! 閏年の判定 (4で割り切れ、かつ「100で割り切れないまたは400で割り切れる」)
        if (mod(in_year, 4) == 0 .and. (mod(in_year, 100) /= 0 .or. mod(in_year, 400) == 0)) then
            days_in_month(2) = 29
        end if

        dayinyear = in_day
        !前の月までを足す。
        do int_month = 1, in_month - 1
            dayinyear = dayinyear + days_in_month(int_month)
        end do
    end subroutine calculate_doy
    


end module mod_keisan_day
