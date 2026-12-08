# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/sub_mat_GCRFTCG_to_ITRFTT.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/sub_mat_GCRFTCG_to_ITRFTT.f90"
!> GCRFTCGからITRFTTへの変換行列の計算をサブルーチンとして独立させる。
!> 他の時間軸での時刻も同時に出力する。
module sub_mat_GCRFTCG_to_ITRFTT
    implicit none


    private                          ! ★これを入れる（SOFAのPIを完全に密閉する）
    public :: mat_GCRFTCG_to_ITRFTT  ! ★これを入れる（外部にこれだけ公開する）

contains

!> 初期時刻からの経過時間(TCG,s)におけるGCRFTCGからIRTFTTへの変換行列の計算。
!> ついでに他の時間軸での時刻も出力する。
subroutine mat_GCRFTCG_to_ITRFTT(in_TCG_keika_sec, &
    &tt1,tt2,ut11,ut12,tai1,tai2,&
    &iau_para_xp_rad, iau_para_yp_rad,iau_para_LOD_millisec, &
    &out_mat_GCRFTCG_to_IRFTT)

    use teisuu_EG, only : tcg1_day_start,tcg2_day_start,&
    &arcsec_to_radian,origin_ModifiedJulianDate,henkan_radian_to_millisecondofarc


    use mod_sofa,only : iau_tcgtt,iau_tttai,iau_taiutc,&
    &iau_XY06,iau_s06,iau_C2IXYS,iau_ERA00,iau_RZ,iau_sp00,iau_pom00,iau_RXR,iau_IR
  
    !20261007の修正で追加。うるう秒がある日でもutc→ut1の補正込みでの変換を正しく計算する。
    use mod_sofa, only : iau_utcut1



    use class_eop_manager,only : get_eop_window!今のxp,yp,dut1を取得する。


    real(8), intent(in) :: in_TCG_keika_sec
    real(8), intent(out) :: out_mat_GCRFTCG_to_IRFTT(1:3,1:3)
    !tt,ut1,taiは出力する。
    real(8), intent(out) :: tt1,tt2,ut11,ut12,tai1,tai2
    !xp,yp,LODは出力する。
    real(8), intent(out) :: iau_para_xp_rad, iau_para_yp_rad,iau_para_LOD_millisec


    !get_eop_windowで今の瞬間のxp,yp,dut1を得る。データの単位はそれぞれarcsec,arcsec,sec(UTC)。
    !今の瞬間も、修正ユリウス日(単位は「日」だけど、型は実数)に変換する。utcの時間軸で。
    real(8) :: now_mjd_utc !今の修正ユリウス日utc。
    real(8) :: out_xp_arcsec,out_yp_arcsec,iau_para_dut1_sec!xp,yp,dut1の出力値。


    !tcgからの時間スケール変化の変数。
    real(8) :: tmp_d1,tmp_d2,tcg1temp,tcg2temp
    real(8) :: utc1,utc2
    real(8) :: tmp_day
    integer :: ierr


    !ITRF→TIRFの変換の極運動行列Wの計算。43/179の式(5.1)に出てくるW、の逆行列であることが判明した20260531。
    !ITRF→TIRFがWなので、TIRF→ITRFはWinvにしている。
    real(8) :: Winv_TIRF_to_ITRF(1:3,1:3)
    real(8) :: locator_sprime_rad!Wの計算に使うs'の値。

    !GCRF→ITRFの変換を計算するための量。
    real(8) :: Oomoji_X,Oomoji_Y,val_s_rad,delta_X_rad,delta_Y_rad
    real(8) :: delta_XX_milliarcsec, delta_YY_milliarcsec
    real(8) :: Qinv_GCRF_to_CIRF(1:3,1:3)
    real(8) :: val_ERA_psi_rad
    real(8) :: Rinv_CIRF_to_TIRF(1:3,1:3)

    !RinvQinvの行列。
    real(8) :: temp_mat(1:3,1:3)


        !経過時間TCG_keika_time(s)を「日」に変換したうえで、 tcg2_day_startを足す。
    tmp_d1 = tcg1_day_start
    tmp_d2 = tcg2_day_start + in_TCG_keika_sec/86400.0d0
    !正規化する。
    tcg1temp=tmp_d1+floor(tmp_d2)
    tcg2temp=tmp_d2-floor(tmp_d2)

    !ここでdut1を取得するサブルーチン。xp,ypも同じデータからとるので、ここで取得しておく。
    !まず今の瞬間tcg1temp,tcg2tempを、修正ユリウス日に変換する。
    !ただし、修正ユリウス日は時間軸によって異なる。いま参照しているデータfinals.all.iau2000.txtは
    !utcのなので、utcでの修正ユリウス日が必要。そのため、tcg→tt→tai→utcをする必要がある。
    !TCG→TT。
    call iau_tcgtt(tcg1temp, tcg2temp, tt1, tt2,ierr)
    if (ierr /= 0) error stop "Error: iau_tcgtt"
    !TT→TAI。
    call iau_tttai(tt1, tt2, tai1, tai2, ierr)
    if (ierr /= 0) error stop "Error: iau_tttai"
    !TAI→UTC。この変換だけはierrで止める条件が緩い。それは閏秒のデータがない場合、ierr=1になるけど、
    !それはデータがないのであって致命的なエラーではないから。
    call iau_taiutc(tai1, tai2, utc1, utc2, ierr)
    if (ierr < 0) error stop "Error: iau_taiutc"

    !変換したutc1,utc2を使って、utcでの修正ユリウス日を計算。
    !origin_ModifiedJulianDate=2400000.5d0である。
    now_mjd_utc=(utc1-origin_ModifiedJulianDate)+utc2!確認済20260510。

    !一日ごとにしかデータが更新されないxp,yp,dut1,LODの瞬間値を計算する。
    !xp,ypはarcsecつまり1/3600°を単位とし、dut1はUTC=UT1=TAIでの1秒を単位とする。
    !LODはミリ秒での出力。UTCの1秒を単位とする。
    !call get_eop_window(now_mjd_utc, out_xp_arcsec,out_yp_arcsec,out_dut1_secUTC,iau_para_LOD_millisec)
    !EOPとはearth orientaion parameters。
    call get_eop_window(now_mjd_utc, out_xp_arcsec,out_yp_arcsec,&
    &iau_para_dut1_sec,iau_para_LOD_millisec,delta_XX_milliarcsec,delta_YY_milliarcsec)

    !mod_sofaで定義した変数に代入。dut1は同じutc秒なのでそのまま。xp,ypはarcsecをradに。
    iau_para_xp_rad=out_xp_arcsec*arcsec_to_radian
    iau_para_yp_rad=out_yp_arcsec*arcsec_to_radian

!↓ut1,ut2の計算。ここでdut1を使う。
    !ut1=utc+dut1で与えられる。dut1は外部のデータから持ってくる。
    !dut1は、他のパラメーターとの重複を避けるためiau_para_をつけている。
    !これは、地球の時点から決まるut1とutcの誤差で、時間に依存して変化して、一定値ではない。
!↓20261007修正。
    !iau_para_dut1_sec / 86400.0d0は、うるう秒の日に正しくない。うるう秒があるときのutcの1日は86401秒なので。
    !もともとはこれ。
    ! ut11 = utc1
    ! ut12 = utc2 + (iau_para_dut1_sec / 86400.0d0)
    !次のライブラリを使う。
    call iau_utcut1(utc1, utc2, iau_para_dut1_sec, &
               ut11, ut12, ierr)

    if (ierr < 0) then
        error stop "Error in iau_utcut1"
    end if


!↑20261007修正。    
    ! 正規化：ut12 を 0 <= ut12 < 1.0 の範囲に収める
    tmp_day = floor(ut12)
    ut11 = ut11 + tmp_day
    ut12 = ut12 - tmp_day
!↑ut1,ut2の計算。ここでdut1を使う。





        !座標変換の三つの直交行列を計算する。Qinv,Rinv,Winvである。
        !単位行列で初期化する。
        call iau_IR(Qinv_GCRF_to_CIRF)
        call iau_IR(Rinv_CIRF_to_TIRF)
        call iau_IR(Winv_TIRF_to_ITRF)
        call iau_IR(out_mat_GCRFTCG_to_IRFTT)

        call iau_XY06(tt1, tt2,Oomoji_X,Oomoji_Y)
        val_s_rad=iau_s06(tt1, tt2,Oomoji_X,Oomoji_Y)


        !ミリarcsecをradに変換する。
        delta_X_rad=delta_XX_milliarcsec/henkan_radian_to_millisecondofarc
        delta_Y_rad=delta_YY_milliarcsec/henkan_radian_to_millisecondofarc

        Oomoji_X=Oomoji_X+delta_X_rad
        Oomoji_Y=Oomoji_Y+delta_Y_rad
    

        !GCRFからCIRFへのQ^{-1}行列の計算。
        call iau_C2IXYS(Oomoji_X, Oomoji_Y,val_s_rad,Qinv_GCRF_to_CIRF)

        val_ERA_psi_rad=iau_ERA00(ut11,ut12)

        !CIRFからTIRFへのR^{-1}行列の計算。
        !iau_RZは、一引の角だけz軸周りに回転させる(符号はサブルーチンの定義を見よ)。
        !従って二引はinoutでなければならず、単位行列にしておくべき。
        call iau_RZ(val_ERA_psi_rad, Rinv_CIRF_to_TIRF)

        ! s' を算出（ほぼゼロだが一貫性のため）
        locator_sprime_rad=iau_sp00(tt1, tt2)
        !TIRFからITRFへのW^{-1}行列の計算。
        call iau_pom00(iau_para_xp_rad, iau_para_yp_rad, locator_sprime_rad, Winv_TIRF_to_ITRF)

        !GCRFからITRFへの変換行列M=W^{-1}R^{-1}Q^{-1}である。
        call iau_RXR(Rinv_CIRF_to_TIRF,Qinv_GCRF_to_CIRF,temp_mat)
        call iau_RXR(Winv_TIRF_to_ITRF,temp_mat,out_mat_GCRFTCG_to_IRFTT)
        
        ! write(*,*) "Check Qinv norm:", norm2(Qinv_GCRF_to_CIRF)
        ! write(*,*) "Check Rinv norm:", norm2(Rinv_CIRF_to_TIRF)
        ! write(*,*) "Check Winv norm:", norm2(Winv_TIRF_to_ITRF)
        ! write(*,*) "M_mat_norm2=",norm2(out_mat_GCRFTCG_to_IRFTT)


end subroutine mat_GCRFTCG_to_ITRFTT



end module sub_mat_GCRFTCG_to_ITRFTT
