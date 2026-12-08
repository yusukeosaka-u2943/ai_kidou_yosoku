# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/mod_sub_force_EarthGravity_wind_J2000.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/mod_sub_force_EarthGravity_wind_J2000.f90"
!> GCRFにおける位置(X,Y,Z)に働く地球重力をGCRFの座標系での(F_X,F_Y,F_Z)で返す。
!> その重力計算の大枠のサブルーチンを記載する。時刻はTCG。入力値は経過時間(s)。
!> サブルーチンでは風の抵抗も考慮しているので、モジュール名にwind_を足した。
module mod_sub_force_EarthGravity_wind_GCRF_TCG
implicit none
    !use mod_rt_to_air_rho_v!ある地点での空気密度と風速を計算する
    !calc_rt_to_rho_v(int_time, vec_rthetaphi,out_rho_kgm3,out_v_kms)を使う。
    !プログラム名はsub_rt_to_rho-v.f90。


!> 地球重力高次項、空気抵抗の関数ポインターを定義するための入出力だけを定めた抽象的なサブルーチンを
!> 格納しておく抽象インターフェース。
abstract interface
    subroutine chikyuu_jyuuryoku_interface( &
                &in_M_GCRFTCG_to_ITRFTT, in_r_ITRFTT_km,keisan_Cnm,keisan_Snm,&
                &out_Force_EG_kms2_GCRFTCG)
        implicit none
        real(8), intent(in) :: in_M_GCRFTCG_to_ITRFTT(1:3,1:3)
        real(8), intent(in) :: in_r_ITRFTT_km(1:3)
        !動的補正を加えた、計算で使う重力係数。
        real(8), intent(in) :: keisan_Cnm(2:,0:),keisan_Snm(2:,0:)
        real(8), intent(out) :: out_Force_EG_kms2_GCRFTCG(1:3)
    end subroutine chikyuu_jyuuryoku_interface

    subroutine kuukiteikou_interface(in_TCG_keika_sec,in_ut11,in_ut12, &
                &in_val_m3_LOD,in_vec_jiten_jiku_houkou_GCRFTCG,&
                &in_M_GCRFTCG_to_ITRFTT, in_RV_GCRF_TCG,in_r_ITRFTT_km,&
                &Force_air_kms2_GCRFTCG)
        implicit none
        real(8), intent(in) :: in_TCG_keika_sec,in_ut11,in_ut12,in_RV_GCRF_TCG(1:6)
        real(8),intent(in) :: in_r_ITRFTT_km(1:3)!ITRFTTに変換した人工衛星の座標。この値はいろんなサブルーチンで使うので、
        real(8), intent(in) :: in_val_m3_LOD!一太陽日のずれLODから計算したm3。
        real(8), intent(in) :: in_vec_jiten_jiku_houkou_GCRFTCG(1:3)
        real(8), intent(in) :: in_M_GCRFTCG_to_ITRFTT(1:3,1:3)
        real(8), intent(out) :: Force_air_kms2_GCRFTCG(1:3)
    end subroutine kuukiteikou_interface    
end interface

! 地球重力高次項の関数ポインター。メインプログラムでセットするからsaveは不要なんだけど(プログラム終了まで残るので)、精神衛生上つけとく。
procedure(chikyuu_jyuuryoku_interface), pointer,save :: pointer_chikyuu_jyuuryoku_force => null()
! 空気抵抗の関数ポインター。
procedure(kuukiteikou_interface), pointer,save :: pointer_kuukiteikou_force => null()


contains

!> 地球重力高次項を考慮するかのonoffの関数ポインター分岐。
subroutine kettei_onoff_chikyuu_jyuuryoku(log_chikyuu_jyuuryoku)
    logical, intent(in) :: log_chikyuu_jyuuryoku

    if ( log_chikyuu_jyuuryoku ) then
        pointer_chikyuu_jyuuryoku_force=>sub_force_EG_GCRFTCG
        else!使わないとき
        pointer_chikyuu_jyuuryoku_force=>dummy_sub_force_EG_GCRFTCG
    end if

end subroutine kettei_onoff_chikyuu_jyuuryoku


!> 空気抵抗を考慮するかのonoffの関数ポインター分岐。
subroutine kettei_onoff_kuukiteikou(log_kuukiteikou)
    logical, intent(in) :: log_kuukiteikou

    if ( log_kuukiteikou ) then
        pointer_kuukiteikou_force=>sub_force_wind_GCRFTCG
        else!使わないとき
        pointer_kuukiteikou_force=>dummy_sub_force_wind_GCRFTCG
    end if

end subroutine kettei_onoff_kuukiteikou




    !> 時刻はin_tt1,in_tt2,in_ut11,in_ut12で入力(単位は全て「日」)、
    !> 位置in_RV_GCRF(1:3)(GCRFTCGでのX,Y,Z、単位km)での地球重力の高次項、
    !> および速度in_RV_GCRF(4:6)(GCRFTCGでのV_X,V_Y,V_Z、単位km/s)での空気抵抗、
    !> を足したものをITRFTTで計算した後、GCRFTCGで返す。力というか、加速度の単位で。
    !> 加速度の単位km/s^2はGCRFTCGでの値。重力の主要項はGCRFTCG系で計算しておく。
    !> GCRFTCG→ITRFTTの回転のために、xp,ypのデータを取得しておく必要がある。
    !> 大気状態の計算のために、TCGでの経過時間も引数にする。calc_rt_to_rho_v3で使う。
    !> sub_force_EG_wind_GCRF_TCG_secを分離して、地球重力と風速に分ける。
    !> 地球重力の方は動的補正をしたCnm,Snmを引数として持つ。
    subroutine sub_force_EG_GCRFTCG( &
                &in_M_GCRFTCG_to_ITRFTT, in_r_ITRFTT_km,keisan_Cnm,keisan_Snm,&
                &out_Force_EG_kms2_GCRFTCG)
        use teisuu_EG, only : para_LG!my,max_nm
        use spice_interfaces, only : mxv,mtxv    
        use mod_force_EG, only : force_EG_ITRFTT_pines!,force_EG_ITRF_TT
!in_TCG_keika_sec,in_tt1,in_tt2,in_ut11,in_ut12,
        real(8), intent(in) :: in_M_GCRFTCG_to_ITRFTT(1:3,1:3)
        real(8), intent(in) :: in_r_ITRFTT_km(1:3)

        !動的補正を加えた、計算で使う重力係数。
        real(8), intent(in) :: keisan_Cnm(2:,0:),keisan_Snm(2:,0:)
        real(8), intent(out) :: out_Force_EG_kms2_GCRFTCG(1:3)
        


    !地心座標ITRF-TT系での地球重力のxyz成分。
    real(8) :: Force_ITRF_TT_EG_kms2(1:3)
    !GCRF-TCG系での地球重力のxyz成分。
    !real(8) :: Force_EG_GCRF_TCG_kms2(1:3)!GCRFTCGで出力する。
    real(8) :: Force_EG_GCRF_TT_kms2(1:3) !空間軸をGCRFに戻したけど、時間軸がTTのままの中間状態。


        !vec_r_itrf_kmを用いて地球の重力Force_itrf_EG_kms2を地心座標系で計算する。
        !ファイル名mod_sub_force_for_tougou.f90のモジュールmod_force_tougouにある。
        !動的補正を行ったCnm,Snmはこのサブルーチンのforce_gra_nmに渡す。
        !call force_EG_ITRF_TT(max_nm,in_r_ITRFTT_km,&
        !&keisan_Cnm,keisan_Snm,Force_ITRF_TT_EG_kms2)
        !テストではpinesの方が少し遅いけど、特定点がないというメリットを優先して切り替える。
        call force_EG_ITRFTT_pines(in_r_ITRFTT_km,keisan_Cnm,keisan_Snm,Force_ITRF_TT_EG_kms2)


        !地心座標系で計算した力をGCRF系に戻す。GCRF→ITRFの座標変換の行列rot_GCRF_to_ITRFは直交行列なので、
        !逆行列は転置行列である。そのため、行列の転置m1^T * ベクトルvの計算 (3x3^T * 3)を行うmtxvを使えばよい。
        call mtxv(in_M_GCRFTCG_to_ITRFTT, Force_ITRF_TT_EG_kms2, Force_EG_GCRF_TT_kms2)
        !スケーリングを戻す。        
        out_Force_EG_kms2_GCRFTCG=Force_EG_GCRF_TT_kms2*(1.0d0-para_LG)

        !これで、地球重力の高次項はGCRFTCGに戻すことができた。


    end subroutine sub_force_EG_GCRFTCG
    
    !地球重力高次項を使わないときのサブルーチン。
    subroutine dummy_sub_force_EG_GCRFTCG( &
                &in_R_GCRFTCG_to_ITRFTT, in_r_ITRFTT_km,keisan_Cnm,keisan_Snm,&
                &out_Force_EG_kms2_GCRFTCG)
        real(8), intent(in) :: in_R_GCRFTCG_to_ITRFTT(1:3,1:3)
        real(8), intent(in) :: in_r_ITRFTT_km(1:3)
        !動的補正を加えた、計算で使う重力係数。
        real(8), intent(in) :: keisan_Cnm(2:,0:),keisan_Snm(2:,0:)
        real(8), intent(out) :: out_Force_EG_kms2_GCRFTCG(1:3)
        out_Force_EG_kms2_GCRFTCG=0.0d0
     end subroutine dummy_sub_force_EG_GCRFTCG       

    !> 時刻はin_ut11,in_ut12で入力(単位は全て「日」)、
    !> 位置in_RV_GCRF(1:3)(GCRFTCGでのX,Y,Z、単位km)
    !> および速度in_RV_GCRF(4:6)(GCRFTCGでのV_X,V_Y,V_Z、単位km/s)での空気抵抗、
    !> の加速度km/s^2をGCRFTCGで計算する。
    !> 大気状態の計算のために、TCGでの経過時間も引数にする。calc_rt_to_rho_v3で使う。
    subroutine sub_force_wind_GCRFTCG(in_TCG_keika_sec,in_ut11,in_ut12, &
        &in_val_m3_LOD,in_vec_jiten_jiku_houkou_GCRFTCG,&
        &in_M_GCRFTCG_to_ITRFTT, in_RV_GCRF_TCG,in_r_ITRFTT_km,&
        &Force_air_kms2_GCRFTCG)
        use mod_kantan_func, only : gaiseki!外積の計算を使う。
        use spice_interfaces, only : mxv,mtxv
        use teisuu_EG, only : para_LG,omega_jiten_WGS84_ITRFTT,C_D_keisuu,Area_to_Mass_air_m2kg
        use mod_rt_to_air_rho_v, only : pointer_air_rho_v
        
        real(8), intent(in) :: in_TCG_keika_sec,in_ut11,in_ut12,in_RV_GCRF_TCG(1:6)
        real(8),intent(in) :: in_r_ITRFTT_km(1:3)!ITRFTTに変換した人工衛星の座標。この値はいろんなサブルーチンで使うので、
        !dxdtで計算してからここに渡す。
        real(8), intent(in) :: in_val_m3_LOD!一太陽日のずれLODから計算したm3。
        !real(8), intent(in) :: in_rot_W(1:3,1:3)!極運動行列W。
        real(8), intent(in) :: in_vec_jiten_jiku_houkou_GCRFTCG(1:3)
        real(8), intent(in) :: in_M_GCRFTCG_to_ITRFTT(1:3,1:3)
        real(8), intent(out) :: Force_air_kms2_GCRFTCG(1:3)



    !ある時刻、場所での空気の密度(kg/m3)と速度(km/s)。ITRFTT系での値。
    real(8) :: air_rho_kgm3,air_v_kms(1:3)

    !teisuu_Starsに移動した。相対論の計算でも使うので。
    !real(8) :: vec_jiten_jiku_houkou_GCRFTCG(1:3)!地球の自転軸。成分はGCRFTCG系。

    !風速1は局地風速。風速2は共回転。
    real(8) :: fuusoku1(1:3),fuusoku2(1:3),air_V_kms_GCRFTCG(1:3)
    real(8) :: soutaisokudo(1:3), ookisa_soutaisokudo!, Force_air_kms2_GCRFTCG(1:3)

        ! !今の時刻でのITRFTTでの地球の自転軸。xp,ypから計算式を自分で実装したもの。
        ! !SOFAのライブラリが使えるらしいのでテスト段階でだけ使う予定。
        ! real(8) :: vec_jiten_jiku_houkou_ITRFTT_jisaku(1:3)
        !今の時刻での自転の角速度GCRFTCG。
        real(8) :: jiten_omega_GCRFTCG_invs
        !今の時刻での自転の角速度ITRFTTT。
        real(8) :: now_jiten_omega_ITRFTT_invs



        !次に空気抵抗を計算する。ITRFTT系での位置座標はvec_r_ITRF_TT_kmである(単位km)。
        !この場所での大気の密度kg/m3と風速km/sを計算する。m,sともにITRFTTの時空間軸。風速のベクトルはITRFTT。
        !ただし、msiscalc,hwm14の演算用に渡す時刻はut1である。
        !大気状態の瞬間値の計算のためにin_TCG_keika_secも渡す。
        !call calc_rt_to_rho_v3(in_TCG_keika_sec,in_ut11,in_ut12, in_r_ITRFTT_km,air_rho_kgm3,air_v_kms)
        !call calc_rt_to_rho_v_dtm2020_hwm14(in_TCG_keika_sec,in_ut11,in_ut12, in_r_ITRFTT_km,air_rho_kgm3,air_v_kms)
        !関数ポインターにした。
        call pointer_air_rho_v(in_TCG_keika_sec,in_ut11,in_ut12, in_r_ITRFTT_km,air_rho_kgm3,air_v_kms)

        
        !局所的な対地風速をGCRFTCGに変換する。km/sなのでスケール変換は不要。
        call mtxv(in_M_GCRFTCG_to_ITRFTT, air_v_kms, fuusoku1)




        ! !自転軸をGCRFTCGに変換する。
        ! call mtxv(in_R_GCRFTCG_to_ITRFTT, vec_jiten_jiku_houkou_ITRFTT, vec_jiten_jiku_houkou_GCRFTCG)

        !瞬間的な角速度を計算する。ITRFTTでの値。
        !1太陽日は、平均で86400秒。平均角速度wで1太陽日で86400w rad回転する。
        !一方、LODがあれば1太陽日は86400+LOD秒。そのときの瞬間角速度w'のまま回転するとして、1太陽日での回転角は
        !(86400+LOD)w'。1太陽日での回転角は等しいので、86400w=(86400+LOD)w'。
        !LODはミリ秒の単位なので、0.001をかけて秒に戻す。
        !now_jiten_omega_ITRFTT_invs=omega_jiten_WGS84_ITRFTT*(86400.0d0/(86400.0d0+iau_para_LOD_millisec*0.001d0))
        !m3を使うことにする。値は同じだけど。Omega(1+m3)が角速度の大きさの瞬間値。
        now_jiten_omega_ITRFTT_invs=omega_jiten_WGS84_ITRFTT*(1.0d0+in_val_m3_LOD)
        
        
        !GCRFTCGに変換する。d TT/d TCG=1-LGを掛ける。w_TCG Δt_TCG= w_TT Δt_TTが回転角なので。
        jiten_omega_GCRFTCG_invs= now_jiten_omega_ITRFTT_invs*(1.0d0-para_LG)


        !GCRFTCGでの風速に変換する。
        call gaiseki(in_vec_jiten_jiku_houkou_GCRFTCG, in_RV_GCRF_TCG(1:3), fuusoku2)!自転軸とGCRFTCGでの座標の外積。
        fuusoku2=fuusoku2*jiten_omega_GCRFTCG_invs!自転の角速度GCRFTCGを掛けて、風速を得る。
        

        air_V_kms_GCRFTCG=fuusoku1+fuusoku2!これで局所的な風速がGCRFTCG系で求まった。

        !相対速度とその大きさ。
        soutaisokudo(1:3)=in_RV_GCRF_TCG(4:6)-air_V_kms_GCRFTCG(1:3)
        ookisa_soutaisokudo=norm2(soutaisokudo)!norm2はsqrt(sum x_j^2)を計算する。2008以降で使えるコマンド。

        !相対速度はすでにGCRFTCGになっているけど、空気密度、A/Mはなってない。合わせて1/mの分をTTからTCGにするために
        !1-LGをかける。
        Force_air_kms2_GCRFTCG=-0.5d0*air_rho_kgm3*C_D_keisuu*Area_to_Mass_air_m2kg*&
        &ookisa_soutaisokudo*soutaisokudo*(1.0d0-para_LG)*1000.0d0!最後の×1000は、
        !大気密度とA/mの結果、長さの単位が1/mになっているのを1/kmに直すため。

    end subroutine sub_force_wind_GCRFTCG
  


    !> 空気抵抗を考えないときのサブルーチン。
    subroutine dummy_sub_force_wind_GCRFTCG(in_TCG_keika_sec,in_ut11,in_ut12, &
        &in_val_m3_LOD,in_vec_jiten_jiku_houkou_GCRFTCG,&
        &in_M_GCRFTCG_to_ITRFTT, in_RV_GCRF_TCG,in_r_ITRFTT_km,&
        &Force_air_kms2_GCRFTCG)
        !use mod_rt_to_air_rho_v, only : calc_rt_to_rho_v3
        real(8), intent(in) :: in_TCG_keika_sec,in_ut11,in_ut12,in_RV_GCRF_TCG(1:6)
        real(8),intent(in) :: in_r_ITRFTT_km(1:3)!ITRFTTに変換した人工衛星の座標。この値はいろんなサブルーチンで使うので、
        real(8), intent(in) :: in_val_m3_LOD!一太陽日のずれLODから計算したm3。
        real(8), intent(in) :: in_vec_jiten_jiku_houkou_GCRFTCG(1:3)
        real(8), intent(in) :: in_M_GCRFTCG_to_ITRFTT(1:3,1:3)
        real(8), intent(out) :: Force_air_kms2_GCRFTCG(1:3)

        !ある時刻、場所での空気の密度(kg/m3)と速度(km/s)。ITRFTT系での値。
        !real(8) :: air_rho_kgm3,air_v_kms(1:3)

        !実際は必要ないんだけど、onoffの効果をターミナルで確認するために臨時に使う。
        !call calc_rt_to_rho_v3(in_TCG_keika_sec,in_ut11,in_ut12, in_r_ITRFTT_km,air_rho_kgm3,air_v_kms)
        
        Force_air_kms2_GCRFTCG=0.0d0
    end subroutine dummy_sub_force_wind_GCRFTCG

end module mod_sub_force_EarthGravity_wind_GCRF_TCG
