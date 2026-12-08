# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/sofa/mod_sub_utc_to_tcg.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/sofa/mod_sub_utc_to_tcg.f90"
!> utc='2026-01-28T12:00:00:000000000'の形式の時間をTCGに変換する。
!> 変換のサブルーチンは全てSOFAを使う。
!> 出力されるTCGでの値はtcg1, tcg2で、単位は「日」。
!> 例えば2000-1-1-00:00:00は2451544.50074くらい。tcg1は整数部分であるが、
!> 小数部分も一部含み、.0または.5で終る実数。tcg2は残り部分。今の例では
!> tcg1=2451544.5d0,tcg2=0.00074d0ということ。
module mod_sub_utc_to_tcg
    !20261007修正。間違いではないが、モジュール全体でuseするのは不用意な計算を阻止するという設計思想に反する。
    !use mod_sofa
    implicit none
    
contains

    subroutine henkan_utc_to_tcg(utc_str, tcg1, tcg2)
!20261007モジュールの使用を移動してきた。
use mod_sofa, only : iau_dtf2d,iau_utctai,iau_taitt,iau_tttcg
    
    ! 入力：'YYYY-MM-DDTHH:MM:SS:NNNNNNNNN'
    character(len=29), intent(in) :: utc_str
    ! 出力：TCG (Split-JD)
    real(8), intent(out) :: tcg1, tcg2
    
    ! 内部変数
    integer :: iy, im, id, ih, imin, isec, inano
    real(8) :: utc1, utc2, tai1, tai2, tt1, tt2!, tmp_d1, tmp_d2←最後の二つは20261007の修正で使わなくなった。
    !real(8) :: time_fraction←20261007の修正で使わなくなった。
    integer :: ierr
    !real(8) :: out1,out2 !iau_cal2jdでの出力。←20261007の修正で使わなくなった。

    ! 1. 文字列パース
    read(utc_str(1:4), *) iy
    read(utc_str(6:7), *) im
    read(utc_str(9:10), *) id
    read(utc_str(12:13), *) ih
    read(utc_str(15:16), *) imin
    read(utc_str(18:19), *) isec
    read(utc_str(21:29), *) inano



    !潮汐の計算だったと思うけど、2010年以降の計算式鹿実装していない。よって、
    !2009年以前であれば止める。
    if(iy<2010)then
        write(*,*) "Error! year<2010"
        error stop
    end if

    !↓時分秒が正常な範囲になかったら止めるようにする。
    if (ih < 0 .or. ih >= 24) then
        write(*,*) "Error: 時(Hour)の値がおかしいです。ih =", ih
        error stop
    end if

    if (imin < 0 .or. imin >= 60) then
        write(*,*) "Error: 分(Minute)の値がおかしいです。imin =", imin
        error stop
    end if

    ! ※うるう秒の瞬間（23:59:60）を許容するため、秒は60まで許すのが宇宙標準の鉄則です
    if (isec < 0 .or. isec > 60) then
        write(*,*) "Error: 秒(Second)の値がおかしいです。isec =", isec
        error stop
    end if

    if (inano < 0 .or. inano >= 1000000000) then
        write(*,*) "Error: ナノ秒(Nanosecond)の値がおかしいです。inano =", inano
        error stop
    end if
    !↑時分秒が正常な範囲になかったら止めるようにする。

    ! 2. カレンダー日付の午前0時のユリウス日を、修正ユリウス日として計算。
    ! iau_cal2jdは、 西暦年月日の午前0時の瞬間をユリウス日として出力する。
    ! ただし、出力のout1は常に2400000.5d0(修正ユリウス日の起点、のユリウス日)であり、
    ! out2は修正ユリウス日である。
    !カレンダーに存在しない日付はここで弾かれる。
!↓20261007修正。うるう秒に対応していなかったのと、
!time_fractionにおいて、うるう秒以外でも60秒の入力ができていたので。
!もともとはこうだった。
    ! call iau_cal2jd(iy, im, id, out1, out2, ierr)
    ! if (ierr /= 0) then
    !     write(*,*) "Error in iau_cal2jd: ierr =", ierr
    !     write(*,*) "そんな日付は存在しないか、計算対象の範囲外。"
    !     stop
    ! end if

    ! ! 3. 時刻成分を「日」単位の小数に変換。 iau_jd2jdで使うため。
    ! time_fraction = (dble(ih) * 3600.0d0 + dble(imin) * 60.0d0 + &
    !                  dble(isec) + (dble(inano) * 1.0d-9)) / 86400.0d0

    ! ! 4. 加算と正規化（ここが桁落ち防止の要）
    ! ! 基本的にout2の方がout1より小さいので、一旦tmp_d2でまとめる。
    ! tmp_d1 = out1
    ! tmp_d2 = out2 + time_fraction
    ! !この時点ではtmp_d2は必ずしも0以上1未満の値ではない。

    ! !次のようにして、.5で終るut1と、0以上1未満のutc2に分割する。
    ! utc1 = tmp_d1 + floor(tmp_d2)
    ! utc2 = tmp_d2 - floor(tmp_d2)
!うるう秒に対応するためにiau_DTF2Dを使う。
call iau_dtf2d('UTC', iy, im, id, ih, imin, &
    dble(isec) + dble(inano)*1.0d-9, utc1, utc2, ierr)

if (ierr /= 0) then
    write(*,*) "Error or warning in iau_DTF2D: ierr =", ierr
    write(*,*) "UTC input: ", utc_str
    error stop
end if
!↑20261007修正。


    ! 5. 時間スケール変換
    ! iau_utctai: UTCからTAIへの変換。うるう秒を考慮する。
    call iau_utctai(utc1, utc2, tai1, tai2, ierr)
    if (ierr /= 0) then
        write(*,*) "Error in iau_utctai: ierr =", ierr
        error stop
    end if

    ! iau_taitt: TAIからTT（地球時）への変換。
    ! 地球表面における時計の進みを基準としたスケールに変換。
    call iau_taitt(tai1, tai2, tt1, tt2, ierr)
    if (ierr /= 0) then
        write(*,*) "Error in iau_taitt: ierr =", ierr
        error stop
    end if

    ! iau_tttcg: TTからTCG（地心座標時）への変換。
    ! 相対論的効果を考慮し、地球中心を基準とした時空スケールに変換。
    call iau_tttcg(tt1, tt2, tcg1, tcg2, ierr)
        if (ierr /= 0) then
        write(*,*) "Error in iau_tttcg: ierr =", ierr
        error stop
    end if

    end subroutine henkan_utc_to_tcg

end module mod_sub_utc_to_tcg
