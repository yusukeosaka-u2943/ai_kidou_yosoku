# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/build_dagger50_v1/src/sub_rt_to_air_rho-v_for_tougou.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/build_dagger50_v1/src/sub_rt_to_air_rho-v_for_tougou.f90"
!> 20260404の理解として、msis,hwmに入力する時刻はUT1。
!> 空間の座標系はITRF-TT。計算される密度kg/m3、風速km/sはkm_ITRFTTで、s_ITRFTTである。
!> 時刻UT1および地心座標系ITRFTTでのxyz座標の値を入力として、
!> その場所/時刻における大気の密度をkg/m3で、また地心座標系での
!> 風速をkm/sで返すサブルーチンがcalc_rt_to_rho_v3。説明書きを置くところが間違ってる気がする。
!> 時刻の入力は14桁の整数input_valでyyyyMMddhhmmss。
!> 位置の入力は地心座標系のr,theta,phi。
!> SW-All.csvからf10.7とapの値を読み込む。パイソンスクリプトextract_sw.pyを使う。
!> nrlmsis2.1で空気密度を計算し、hwm14で(地心座標系での)風速を計算する。
!> 
!> 20261006の理解。utがut1であるかどうかは確認できてない。nrlmsisではut1を渡すけど、dtm2020では局所時刻を渡す。
!> 局所時刻の計算方法がいまのプログラムのように15でわった値でいいのかは確認していない。20261006の修正は、
!> dtm2020で渡す引数をut1そのものではなく、局所時刻に変更したこと。
module mod_rt_to_air_rho_v
    use history_mlp_control, only: history_mlp_enabled, history_mlp_scale, history_mlp_last_rho, history_mlp_last_effective, history_mlp_features

    implicit none
    
!> 空気の密度、速度を計算するサブルーチンを選択できるようにする。
abstract interface
    subroutine air_rho_v_interface(&
        &in_TCG_keika_sec,in_ut11,in_ut12,vec_xyz_km_ITRFTT,out_rho_kgm3,out_v_kms)
        implicit none
        real(8), intent(in) :: in_TCG_keika_sec,in_ut11,in_ut12
        real(8), intent(in) :: vec_xyz_km_ITRFTT(1:3)
        real(8), intent(out) :: out_rho_kgm3,out_v_kms(1:3)
    end subroutine air_rho_v_interface
end interface



interface
    function ap2kp(ap0)
        implicit none
        real(4) :: ap0
        real(4) :: ap2kp
    end function ap2kp
end interface

! 空気の密度、風速を計算する関数ポインター。
procedure(air_rho_v_interface), pointer,save :: pointer_air_rho_v => null()



contains

!> 空気抵抗を考慮するときの、密度と風速のモデルの関数ポインター分岐。
subroutine kettei_air_model(log_kuukiteikou,mojiretsu_model)
    use teisuu_EG, only : use_dtm_density_scale,dtm_density_scale_S
    logical, intent(in) :: log_kuukiteikou
    character(len=*), intent(in) :: mojiretsu_model
    if ( log_kuukiteikou ) then
        if ( mojiretsu_model=="nrlmsis2.1:hwm14" ) then
            pointer_air_rho_v=>calc_rt_to_rho_v_nrlmsis21_hwm14
        else if( mojiretsu_model=="DTM2020:hwm14" )then
            pointer_air_rho_v=>calc_rt_to_rho_v_dtm2020_hwm14
        else if( mojiretsu_model=="nrlmsis2.1:NoLocalWind" )then
            pointer_air_rho_v=>calc_rt_to_rho_v_nrlmsis21_NoLocalWind
        else if( mojiretsu_model=="DTM2020:NoLocalWind" )then
            pointer_air_rho_v=>calc_rt_to_rho_v_dtm2020_NoLocalWind
        else
            write(*,*) "error, no such a model!"
            error stop
        end if

        if (mojiretsu_model=="DTM2020:hwm14" .or. mojiretsu_model=="DTM2020:NoLocalWind") then
            if (use_dtm_density_scale) then
                write(*,*) "DTM2020 density scale: ON, S = ", dtm_density_scale_S
            else
                write(*,*) "DTM2020 density scale: OFF (effective S = 1)"
            end if
        end if
    end if

end subroutine kettei_air_model



!> calc_rt_to_rho_v2を変更。時間の引数はut1にした。20260404の理解に基づいて。
!> 場所vec_xyz_km(地心座標系ITRFTTまたはwgs84での直角座標表示)における
!> 大気の密度kg/m3と地心座標系ITRFTTでの風速km/s。sもs_ITRFTT。
!> msiscalc,hwm14に渡す時間の引数はUT1である。
!> F10.7などの瞬間値を計算するために、TCGでの時刻も引数に入れている。tcg1,2ではなく
!> 初期時刻からの経過時間だけでいい。
!> calc_rt_to_rho_v3の名前を変えた。
subroutine calc_rt_to_rho_v_nrlmsis21_hwm14(in_TCG_keika_sec,in_ut11,in_ut12,vec_xyz_km_ITRFTT,out_rho_kgm3,out_v_kms)
    use hwm14_manual !hwm14を自分でモジュールにしたもの。
    use mod_sub_convert_UT1_to_yeardaysec, only : sub_convert_UT1_to_yeardaysec

    use msis_constants !kind=rpでも使う。
    use msis_calc!密度計算のサブルーチンmsiscalcを使う。
    
    use teisuu_EG, only : stl_dummy_hwm, f107a_dummy_hwm, f107_dummy_hwm,henkan_do_to_rad,&
    &idx_1d_min,idx_1d_max,hairetsu_1day_sec_TCG,hairetsu_F107_81avg,hairetsu_F107_obs,&
    &idx_3h_min, idx_3h_max,hairetsu_3h_sec_TCG,hairetsu_ap_avg,hairetsu_ap_3h
    
    use coord_transform_itrf_to_geo, only : geocentric_to_geodetic2_msis

    real(8), intent(in) :: in_TCG_keika_sec,in_ut11,in_ut12
    real(8), intent(in) :: vec_xyz_km_ITRFTT(1:3)
    real(8), intent(out) :: out_rho_kgm3,out_v_kms(1:3)




    !msiscalcでの入出力変数。
    real(kind=rp) :: day_msis,utsec_msis,geo_koudo_km_msis,geo_ido_deg_msis,geo_keido_deg_msis
    !real(kind=rp) :: sfluxavg_msis,sflux_msis,ap_msis(1:7)
    real(kind=rp) :: tn_msis, dn_msis(1:10),tex_msis

    !hmw14での入出力変数。
    real(4) :: sec, alt_km, chiri_ido_deg, chiri_keido_deg!, stl_hwm, f107a_hwm, f107_hwm
    real(4) :: w(2)

    !hwmのapの配列は2。ここでしか使わないので、モジュールから戻した。
    real(4) :: ap_hwm(1:2)



    real(8) :: v_wind_ecef_msec(1:3)
    real(8) :: v_north, v_east, vx, vy, vz
!    real(8) :: geo_ido_rad, geo_keido_rad




    integer(4) :: iyd !hwm14で使う、yyyddd形式。1900年基準。
    integer       :: day_of_year      ! 年初からの経過日数
    real(8) :: sec_of_day_ut1 !その日での経過秒(ut1)。




!瞬間値の計算。
        ! idx_1d_max, idx_3h_min 等はモジュール変数として既知とする
    ! last_idx_1d, last_idx_3h は前回呼び出し時のインデックスを保持
    integer, save :: last_idx_1d = 0!初期値を代入している。値が変わったら更新され、しかも保持される。
    integer, save :: last_idx_3h = 0
    integer       :: int_i, int_j, int_k, i_p, i_n
    real(rp)      :: frac_1d, frac_3h
    real(rp)      :: val_past, val_next

    !計算している現在時刻の直近の過去を表す引数。1日ごとと3時間ごと。
    integer :: idx_1d,idx_3h


    !地理緯度、地理経度のsin,cos。
    real(8) :: sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido


    !UT1時間を、その日がその年の中で何日目かday_of_yearと、
    !yyydddの整数iydとその日のうちの経過秒(ut1)sec_od_dayに変換する。
    !日について、day_of_yearはmsiscalcに使い、iydはhwmに使う。
     call sub_convert_UT1_to_yeardaysec(in_ut11,in_ut12, day_of_year, iyd, sec_of_day_ut1)


    !時間に関してmsiscalcに渡す変数。
    !経過日数とその日の経過秒数をrp型実数に。
    day_msis = real(day_of_year,kind=rp)
    utsec_msis = real(sec_of_day_ut1,kind=rp)


    !時間に関してhwm14に渡す変数。
    ! HWM14用の形式(1900年基準のyyydddの6桁)
    !でもhwm14は年情報を使ってないっぽい。年だけ変えて比べたけど同じ数字だった。
    !hmw14では単精度にする。
    sec=real(sec_of_day_ut1,kind=4)
    
    !モジュールteisuuに移動した。
    !その他、hmw14でのダミー変数も与えておく。stl,f107,f107aはhwm14では使ってない。
    !stl_hwm=0.0
    !f107_hwm=0.0
    !f107a_hwm=0.0


    ! !地心座標系から地理高度、緯度経度の計算。
    ! call geocentric_to_geodetic(r_km, theta_rad, phi_rad, &
    ! &geo_koudo_km_msis, geo_ido_deg_msis, geo_keido_deg_msis)

   ! write(*,*) "1", vec_xyz_km

    !地理緯度、地理経度のsin,cosも返すことにした。計算スピードを上げるため。
    call geocentric_to_geodetic2_msis(vec_xyz_km_ITRFTT, &
        &geo_koudo_km_msis, geo_ido_deg_msis, geo_keido_deg_msis,&
        &sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido)

    ! sin_geo_ido=sin(geo_ido_rad)
    ! cos_geo_ido=cos(geo_ido_rad)
    ! sin_geo_keido=sin(geo_keido_rad)
    ! cos_geo_keido=cos(geo_keido_rad) 


    !hwm14のために単精度化。
    alt_km=real(geo_koudo_km_msis,kind=4)
    chiri_ido_deg=real(geo_ido_deg_msis,kind=4)
    chiri_keido_deg=real(geo_keido_deg_msis,kind=4)


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!↓瞬間値ここまで。!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! --- SW-ALL.csvのデータから瞬間値を得る (最適化・高精度版) ---


    ! ---------------------------------------------------------
    ! 1. 1日データのインデックス検索 (F10.7用)
    ! ---------------------------------------------------------
    ! ソルバーの逆走を考慮し、前回の1つ前から検索開始。下限idx_1d_min(-3)を下回らない
    do int_i = idx_1d_min, idx_1d_max - 1
        if (in_TCG_keika_sec >= hairetsu_1day_sec_TCG(int_i) .and. &
            in_TCG_keika_sec <  hairetsu_1day_sec_TCG(int_i+1)) then
            idx_1d = int_i
            last_idx_1d = int_i
            exit
        end if
    end do

    ! 1日値の線形補間用係数 (0.0～1.0)
    frac_1d = (in_TCG_keika_sec - hairetsu_1day_sec_TCG(idx_1d)) / &
              (hairetsu_1day_sec_TCG(idx_1d+1) - hairetsu_1day_sec_TCG(idx_1d))
    ! F10.7 補間
    !msiscalcに使う。
    sfluxavg_msis = hairetsu_F107_81avg(idx_1d) * (1.0_rp - frac_1d) + &
                    hairetsu_F107_81avg(idx_1d+1) * frac_1d

!↓20261005修正。
    !もとはこれだった。
    !sflux_msis    = hairetsu_F107_obs(idx_1d) * (1.0_rp - frac_1d) + &
    !                hairetsu_F107_obs(idx_1d+1) * frac_1d
    !次のようにした。その理由は、前日の値を取るべきだから。
    !msis_calc.F90のSFLUXにDaily F10.7 for previous dayと説明がある。
    sflux_msis    = hairetsu_F107_obs(idx_1d-1) * (1.0_rp - frac_1d) + &
                    hairetsu_F107_obs(idx_1d) * frac_1d
    !補足説明。idx_1dは、計算している今の瞬間を含む「日」が、計算開始の瞬間を含む「日」から何日後か、を
    !表している。よって、idx_1d-1を引数に持つのは「昨日」の(0時の)量。
    !hairetsu_1day_sec_TCG は、各日のUTC 0時が、計算開始の瞬間から何TCG秒の位置にあるか、の量。          
!↑20261005修正。                    

    ! ---------------------------------------------------------
    ! 2. 3時間データのインデックス検索 (Ap/Kp用)
    ! ---------------------------------------------------------
    do int_j = idx_3h_min, idx_3h_max - 1
        if (in_TCG_keika_sec >= hairetsu_3h_sec_TCG(int_j) .and. &
            in_TCG_keika_sec <  hairetsu_3h_sec_TCG(int_j+1)) then
            idx_3h = int_j
            last_idx_3h = int_j
            exit
        end if
    end do


    ! 3時間値の線形補間用係数
    frac_3h = (in_TCG_keika_sec - hairetsu_3h_sec_TCG(idx_3h)) / &
              (hairetsu_3h_sec_TCG(idx_3h+1) - hairetsu_3h_sec_TCG(idx_3h))

    ! ---------------------------------------------------------
    ! 3. MSIS用 Ap(1:7) 配列の構築 (平均をとってから補間)
    ! ---------------------------------------------------------

              
    ! 現在時刻を挟む「過去側(i_p)」と「未来側(i_n)」の2地点で各Ap値を算出し、最後に補間する
    do int_k = 1, 7
        val_past = 0.0_rp
        val_next = 0.0_rp
        
        i_p = idx_3h      ! 現在のTCG秒の直前にあるUTCスロット
        i_n = idx_3h + 1  ! 現在のTCG秒の直後にあるUTCスロット

        select case (int_k)
        case (1) ! 当日平均Ap (1日データのidx_1dから取得)
            val_past = hairetsu_ap_avg(idx_1d)
            val_next = hairetsu_ap_avg(idx_1d) ! 1日の間は一定
        case (2) ! 現在の3時間値
            val_past = hairetsu_ap_3h(i_p)
            val_next = hairetsu_ap_3h(i_n)
        case (3) ! 3時間前
            val_past = hairetsu_ap_3h(i_p - 1)
            val_next = hairetsu_ap_3h(i_n - 1)
        case (4) ! 6時間前
            val_past = hairetsu_ap_3h(i_p - 2)
            val_next = hairetsu_ap_3h(i_n - 2)
        case (5) ! 9時間前
            val_past = hairetsu_ap_3h(i_p - 3)
            val_next = hairetsu_ap_3h(i_n - 3)
                        !write(*,*) "i_p-3=",i_p-3
            !write(*,*) "i_n-3=",i_n-3
        case (6) ! 12～33時間前平均 (8個の平均)
            val_past = sum(hairetsu_ap_3h(i_p-11 : i_p-4)) / 8.0_rp
            val_next = sum(hairetsu_ap_3h(i_n-11 : i_n-4)) / 8.0_rp
                        !write(*,*) "i_n-4=",i_n-4
            !write(*,*) "i_n-11=",i_n-11
        case (7) ! 36～57時間前平均 (8個の平均)
            val_past = sum(hairetsu_ap_3h(i_p-19 : i_p-12)) / 8.0_rp
            val_next = sum(hairetsu_ap_3h(i_n-19 : i_n-12)) / 8.0_rp
            !write(*,*) "i_n-19=",i_n-19
            !write(*,*) "i_n-12=",i_n-12
        end select

        ! 線形補間してMSIS用配列に格納
        ap_msis(int_k) = val_past * (1.0_rp - frac_3h) + val_next * frac_3h
    end do
!↑瞬間値ここまで。!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

    !hwm14で使うパラメーターを与える。
    !ap_hwm(1)=0.0!ダミー変数。なので、teisuuに移動した。ただしパラメーター属性はない。
    !ap_msisはread_csv_dayで計算した。プログラム実行の初期段階で。
    ap_hwm(1)=0.0d0
    ap_hwm(2)=real(ap_msis(2),kind=4)

    !ここまでで、考える時刻においてcsvファイルからf10.7とapのデータは取り終えた。



    ! --- 2. モデルの実行 ---
    !print *, "Initializing MSIS 2.1..."

    !磁気データとしてap(2:7)を使うためには次のようにする。real(4) :: my_switches(25)
    ! my_switches = 1.0       ! 全て ON（Daily Ap モード）にする
    ! my_switches(9) = -1.0   ! 9番目だけ -1.0（Storm-time ap モード）にする
    ! ! 引数キーワードを使って呼び出す
    ! call msisinit(parmpath='',parmfile='msis21.parm',switch_legacy=my_switches)

    !このサブルーチンを呼ぶプログラムで一度実行しておけば、
    !次の初期化は何度もしなくていい。
    !write(*,*) "Initializing HWM..."
    !call inithwm()  ! ← これを入れないとHWMは正しく動きません

    !大気密度dn_msis(1)(kg/m3)の計算。
    !msisとhwmではapの配列の大きさが違う。msisはap_msis(1:7)で、
    !hwmはap_hwm(1:2)。引数2の値は同じ意味だけど他は違う。
    !write(*,*) "Calling msiscalc..."
    call msiscalc(day_msis,utsec_msis,geo_koudo_km_msis,geo_ido_deg_msis,geo_keido_deg_msis,&
    &sfluxavg_msis,sflux_msis,ap_msis,tn_msis,dn_msis,tex_msis)

    !main.f90の時点では気づかなかった。hwm14の第一引数はyydddの形。
    !yyは20yy年、dddはその瞬間が何日目か。yyydddなのかも。1900年基準とか
    !ちゃんと理解できてない。ただ、今のhwm14はyy部分を使ってないっぽい。
    !write(*,*) "Calling hmw14..."
    call hwm14(iyd, sec, alt_km, chiri_ido_deg, chiri_keido_deg, stl_dummy_hwm, f107a_dummy_hwm, f107_dummy_hwm, ap_hwm, w)

    ! --- 3. ECEF変換 (North, East, Down -> ECEF) ---
    v_north = real(w(1), 8) ! 北向き成分 (Northward, m/s)
    v_east = real(w(2), 8) ! 東向き成分 (Eastward, m/s)

    !地理緯度、地理経度のsin,cosはgeocentric_to_geodetic2で出力させる。
    !こっちに戻ってから計算すると、またラジアンに戻す必要があって二度手間。
    ! geo_ido_rad=geo_ido_deg_msis*henkan_do_to_rad
    ! geo_keido_rad=geo_keido_deg_msis*henkan_do_to_rad

    ! sin_geo_ido=sin(geo_ido_rad)
    ! cos_geo_ido=cos(geo_ido_rad)
    ! sin_geo_keido=sin(geo_keido_rad)
    ! cos_geo_keido=cos(geo_keido_rad) 

    ! 地心座標系への変換。
    vx=-v_east*sin_geo_keido-v_north*sin_geo_ido*cos_geo_keido
    vy=v_east*cos_geo_keido-v_north*sin_geo_ido*sin_geo_keido
    vz=v_north*cos_geo_ido
    
    v_wind_ecef_msec = [vx, vy, vz]

out_rho_kgm3=dn_msis(1)
out_v_kms=v_wind_ecef_msec*0.001d0!m/sをkm/sに換算。

end subroutine calc_rt_to_rho_v_nrlmsis21_hwm14

















!> calc_rt_to_rho_v3をもとに、空気密度の計算をnrlmsis2.1ではなくdtm2020(運用版)を
!> 使うように変更したもの。nrlmsis2.1は型の定義にrpという変数を使っているので、
!> サブルーチン自体を別のものにした。
!> 時間の引数はut1にした。20260404の理解に基づいて。
!> 場所vec_xyz_km(地心座標系ITRFTTまたはwgs84での直角座標表示)における
!> 大気の密度kg/m3と地心座標系ITRFTTでの風速km/s。sもs_ITRFTT。
!> msiscalc,hwm14に渡す時間の引数はUT1である。
!> F10.7などの瞬間値を計算するために、TCGでの時刻も引数に入れている。tcg1,2ではなく
!> 初期時刻からの経過時間だけでいい。
subroutine calc_rt_to_rho_v_dtm2020_hwm14(in_TCG_keika_sec,in_ut11,in_ut12,vec_xyz_km_ITRFTT,out_rho_kgm3,out_v_kms)
    use teisuu_EG, only : use_dtm_density_scale,dtm_density_scale_S
    use hwm14_manual !hwm14を自分でモジュールにしたもの。
    use mod_sub_convert_UT1_to_yeardaysec, only : sub_convert_UT1_to_yeardaysec

    use teisuu_EG, only : stl_dummy_hwm, f107a_dummy_hwm, f107_dummy_hwm,henkan_do_to_rad,&
    &idx_1d_min,idx_1d_max,hairetsu_1day_sec_TCG,hairetsu_F107_81avg,hairetsu_F107_obs,&
    &idx_3h_min, idx_3h_max,hairetsu_3h_sec_TCG,hairetsu_ap_avg,hairetsu_ap_3h,&
    &hairetsu_kp_3h

    use teisuu_EG, only : hairetsu_F107_obs_last81avg

    !DTM2020を実行。
    use m_dtm, only: get_dtm2020
    use coord_transform_itrf_to_geo, only : geocentric_to_geodetic2_ippan

    real(8), intent(in) :: in_TCG_keika_sec,in_ut11,in_ut12
    real(8), intent(in) :: vec_xyz_km_ITRFTT(1:3)
    real(8), intent(out) :: out_rho_kgm3,out_v_kms(1:3)


    !DTM2020での出力。
    real(8) :: airdensity_gcm3, ondo_K


    !dtm2020での入力変数。
    real(8) :: day_dtm,uthour_dtm,geo_koudo_km_dtm,geo_ido_deg_dtm,geo_keido_deg_dtm
    !real(kind=rp) :: sfluxavg_msis,sflux_msis,ap_msis(1:7)
    !real(8) :: tn_msis, dn_msis(1:10),tex_msis

    !hwm14で使うので二成分目だけ残す。
    real(8) :: ap_msis2

        !DTM2020に代入するF10.7とKp指数。
    !f107はちょうど一日前の値、f107mは今の時刻での平均値、
    !kps(1)はちょうど3時間前の値、kps(2)は過去24時間の平均。
    real(8) :: f107,f107m,kps(1:2)

    real(8) :: sum_kp_24h!,kp_3hmae_hokan,kp_chokuzen,kp_chokuzen_no_3h_mae
    real(8) :: ap_3hmae_hokan

    !f107の計算に使う、今からちょうど24時間前の時刻についての量。
    real(8) :: tcg_sec_24h_ago,frac_1d_dtm


    !hmw14での入出力変数。
    real(4) :: sec, alt_km, chiri_ido_deg, chiri_keido_deg!, stl_hwm, f107a_hwm, f107_hwm
    real(4) :: w(2)

    !hwmのapの配列は2。ここでしか使わないので、モジュールから戻した。
    real(4) :: ap_hwm(1:2)



    real(8) :: v_wind_ecef_msec(1:3)
    real(8) :: v_north, v_east, vx, vy, vz
!    real(8) :: geo_ido_rad, geo_keido_rad




    integer(4) :: iyd !hwm14で使う、yyyddd形式。1900年基準。
    integer       :: day_of_year      ! 年初からの経過日数
    real(8) :: sec_of_day_ut1 !その日での経過秒(ut1)。




!瞬間値の計算。
        ! idx_1d_max, idx_3h_min 等はモジュール変数として既知とする
    ! last_idx_1d, last_idx_3h は前回呼び出し時のインデックスを保持
    integer, save :: last_idx_1d = 0!初期値を代入している。値が変わったら更新され、しかも保持される。
    integer, save :: last_idx_3h = 0
    integer       :: int_i, int_j, int_k, i_p, i_n
    real(8)      :: frac_1d, frac_3h
    real(8)      :: val_past, val_next

    !計算している現在時刻の直近の過去を表す引数。1日ごとと3時間ごと。
    integer :: idx_1d,idx_3h, idx_1d_dtm

    integer, save :: last_idx_1d_dtm = -3

    !地理緯度、地理経度のsin,cos。
    real(8) :: sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido


!20261006修正。局所時刻を与えるため。
real(8) :: localhour_dtm




    !UT1時間を、その日がその年の中で何日目かday_of_yearと、
    !yyydddの整数iydとその日のうちの経過秒(ut1)sec_od_dayに変換する。
    !日について、day_of_yearはmsiscalcに使い、iydはhwmに使う。
     call sub_convert_UT1_to_yeardaysec(in_ut11,in_ut12, day_of_year, iyd, sec_of_day_ut1)


    !時間に関してdtm2020に渡す変数。
    !経過日数とその日の経過時間(秒数/3600)。
    day_dtm = real(day_of_year)
    uthour_dtm = sec_of_day_ut1/3600.0d0


    !時間に関してhwm14に渡す変数。
    ! HWM14用の形式(1900年基準のyyydddの6桁)
    !でもhwm14は年情報を使ってないっぽい。年だけ変えて比べたけど同じ数字だった。
    !hmw14では単精度にする。
    sec=real(sec_of_day_ut1,kind=4)
    

    !地理緯度、地理経度のsin,cosも返すことにした。計算スピードを上げるため。
    call geocentric_to_geodetic2_ippan(vec_xyz_km_ITRFTT, &
        &geo_koudo_km_dtm, geo_ido_deg_dtm, geo_keido_deg_dtm,&
        &sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido)

!20261006修正。
! 地方平均太陽時 [時間]。経度は度単位、東経が正。
! moduloで結果を0以上24未満に収める。
localhour_dtm = modulo(uthour_dtm + geo_keido_deg_dtm/15.0d0, 24.0d0)




    !hwm14のために単精度化。
    alt_km=real(geo_koudo_km_dtm,kind=4)
    chiri_ido_deg=real(geo_ido_deg_dtm,kind=4)
    chiri_keido_deg=real(geo_keido_deg_dtm,kind=4)


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!↓瞬間値ここまで。!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! --- SW-ALL.csvのデータから瞬間値を得る (最適化・高精度版) ---


    ! ---------------------------------------------------------
    ! 1. 1日データのインデックス検索 (F10.7用)
    ! ---------------------------------------------------------
    ! ソルバーの逆走を考慮し、前回の1つ前から検索開始。下限idx_1d_min(-3)を下回らない
    do int_i = idx_1d_min, idx_1d_max - 1
        if (in_TCG_keika_sec >= hairetsu_1day_sec_TCG(int_i) .and. &
            in_TCG_keika_sec <  hairetsu_1day_sec_TCG(int_i+1)) then
            idx_1d = int_i
            last_idx_1d = int_i
            exit
        end if
    end do

    ! 1日値の線形補間用係数 (0.0～1.0)
    frac_1d = (in_TCG_keika_sec - hairetsu_1day_sec_TCG(idx_1d)) / &
              (hairetsu_1day_sec_TCG(idx_1d+1) - hairetsu_1day_sec_TCG(idx_1d))
    ! F10.7 補間
    !DTM2020に使う。
    !20261010修正。今までは→今を中心にした81日平均値。nrlmsisではsfluxavg_msisという変数名だった。
    !正しくは、今を中心にした81日平均ではなく過去の81日平均。
    !もともとはこうだった。       
    ! f107m= hairetsu_F107_81avg(idx_1d) * (1.0d0 - frac_1d) + &
    !                 hairetsu_F107_81avg(idx_1d+1) * frac_1d
    !次のようにする。
    f107m= hairetsu_F107_obs_last81avg(idx_1d) * (1.0d0 - frac_1d) + &
                     hairetsu_F107_obs_last81avg(idx_1d+1) * frac_1d


    !今の値はDTMでは使わない。
    ! sflux_msis    = hairetsu_F107_obs(idx_1d) * (1.0_rp - frac_1d) + &
    !                 hairetsu_F107_obs(idx_1d+1) * frac_1d

    ! --- (B) f107 (24時間前 = 1日前の瞬間値) の検索と補間 ---
    tcg_sec_24h_ago = in_TCG_keika_sec - 86400.0d0 ! 現在時刻から24時間(86400秒)巻き戻す

    do int_i = idx_1d_min, idx_1d_max - 1
        if (tcg_sec_24h_ago >= hairetsu_1day_sec_TCG(int_i) .and. &
            tcg_sec_24h_ago <  hairetsu_1day_sec_TCG(int_i+1)) then
            idx_1d_dtm = int_i
            last_idx_1d_dtm = int_i
            exit
        end if
    end do



    frac_1d_dtm = (tcg_sec_24h_ago - hairetsu_1day_sec_TCG(idx_1d_dtm)) / &
                  (hairetsu_1day_sec_TCG(idx_1d_dtm+1) - hairetsu_1day_sec_TCG(idx_1d_dtm))

    f107 = hairetsu_F107_obs(idx_1d_dtm) * (1.0d0 - frac_1d_dtm) + &
           hairetsu_F107_obs(idx_1d_dtm+1) * frac_1d_dtm


    ! ---------------------------------------------------------
    ! 2. 3時間データのインデックス検索 (Ap/Kp用)
    ! ---------------------------------------------------------
    do int_j = idx_3h_min, idx_3h_max - 1
        if (in_TCG_keika_sec >= hairetsu_3h_sec_TCG(int_j) .and. &
            in_TCG_keika_sec <  hairetsu_3h_sec_TCG(int_j+1)) then
            idx_3h = int_j
            last_idx_3h = int_j
            exit
        end if
    end do
!idx_3hは、今から見て直前の3時間値。たとえば今4時1分なら、idx_3hは3時に対応する。

    ! 3時間値の線形補間用係数
    frac_3h = (in_TCG_keika_sec - hairetsu_3h_sec_TCG(idx_3h)) / &
              (hairetsu_3h_sec_TCG(idx_3h+1) - hairetsu_3h_sec_TCG(idx_3h))


!Kpの補間を行う。

!↓20261010の修正。kpの値は、kpの線形補間を使うのではなく、apの線形補間を行い、
!それをkpに変換する必要がある。その変換サブルーチンはap2kpである。
!今回、それ用のインターフェースを作った。
!当初の計算がこれ。
! ! ① kps(1): 3時間遅れのKp
!     ! 現時刻スロット(idx_3h)の「1つ過去(3時間前)」のスロット群をベースに線形補間
!     i_p = idx_3h - 1
!     i_n = idx_3h
!     kp_chokuzen_no_3h_mae = hairetsu_kp_3h(i_p)
!     kp_chokuzen = hairetsu_kp_3h(i_n)
    
!     kp_3hmae_hokan = kp_chokuzen_no_3h_mae*(1.0d0-frac_3h)&
!     &+kp_chokuzen*frac_3h
!     kps(1) = kp_3hmae_hokan / 10.0d0 ! ★10倍整数を元のKpスケール(実数)に戻す
!これを次のようにする。
     i_p = idx_3h - 1
     i_n = idx_3h
!apで線形補間。
ap_3hmae_hokan = hairetsu_ap_3h(i_p) * (1.0d0 - frac_3h) + &
                hairetsu_ap_3h(i_n) * frac_3h
!ap2kpでkpに変換。
kps(1) = real(ap2kp(real(ap_3hmae_hokan, kind=4)), kind=8)
!↑20261010の修正。


    ! ② kps(2): 過去24時間のKp平均値
    ! 過去24時間(計8個分)のスロットの値を足し合わせる
    sum_kp_24h = 0.0d0
    !↓20261010の修正。もともとの式は、計算時刻を起点とした過去24時間の平均値になっていなかった。
    !ちなみに説明は、dtm2020.rstのakp(3)=mean of last 24 hoursにある。
    ! do int_k = 0, 7
    !     ! 現在時刻の直近過去スロット(idx_3h)から、7個前までの計8個を合計
    !     sum_kp_24h = sum_kp_24h + hairetsu_kp_3h(idx_3h - int_k)
    ! end do
    !そこで次のようにする。3時間ごとの帯の中で、現在時刻が占める割合frac_3hも使う。
    sum_kp_24h = sum(hairetsu_kp_3h(idx_3h-7 : idx_3h-1))& !今よりも3~21時間前の値はそのまま足す。
    &+(1.0d0 - frac_3h) * hairetsu_kp_3h(idx_3h-8)& !24時間前を含む3時間帯の値に、24時間に含まれる割合をかける。
    &+frac_3h * hairetsu_kp_3h(idx_3h)!今の3時間帯に、割合をかける。
    !↑20261010の修正。
    ! 8個分を平均し、さらに10で割ってスケールを元に戻す
    kps(2) = (sum_kp_24h / 8.0d0) / 10.0d0




    !配列ap_msisの2成分目だけはhwm１４で使うので残す。
    ! ---------------------------------------------------------
    ! 3. MSIS用 Ap(1:7) 配列の構築 (平均をとってから補間)
    ! ---------------------------------------------------------
    ! 現在時刻を挟む「過去側(i_p)」と「未来側(i_n)」の2地点で各Ap値を算出し、最後に補間する

        i_p = idx_3h      ! 現在のTCG秒の直前にあるUTCスロット
        i_n = idx_3h + 1  ! 現在のTCG秒の直後にあるUTCスロット

            val_past = hairetsu_ap_3h(i_p)
            val_next = hairetsu_ap_3h(i_n)
       

        ! 線形補間してMSIS用配列に格納
        ap_msis2 = val_past * (1.0d0 - frac_3h) + val_next * frac_3h
!↑瞬間値ここまで。!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

    !hwm14で使うパラメーターを与える。
    !ap_hwm(1)=0.0!ダミー変数。なので、teisuuに移動した。ただしパラメーター属性はない。
    !ap_msisはread_csv_dayで計算した。プログラム実行の初期段階で。
    ap_hwm(1)=0.0d0
    ap_hwm(2)=real(ap_msis2,kind=4)
    !ap_hwm(2)=real(ap_msis(2),kind=4)

    !ここまでで、考える時刻においてcsvファイルからf10.7とapのデータは取り終えた。



    ! --- 2. モデルの実行 ---
    !print *, "Initializing MSIS 2.1..."

    !磁気データとしてap(2:7)を使うためには次のようにする。real(4) :: my_switches(25)
    ! my_switches = 1.0       ! 全て ON（Daily Ap モード）にする
    ! my_switches(9) = -1.0   ! 9番目だけ -1.0（Storm-time ap モード）にする
    ! ! 引数キーワードを使って呼び出す
    ! call msisinit(parmpath='',parmfile='msis21.parm',switch_legacy=my_switches)


    !大気密度dn_msis(1)(kg/m3)の計算。
    !msisとhwmではapの配列の大きさが違う。msisはap_msis(1:7)で、
    !hwmはap_hwm(1:2)。引数2の値は同じ意味だけど他は違う。
    !write(*,*) "Calling msiscalc..."
    ! call msiscalc(day_dtm,uthour_dtm,geo_koudo_km_dtm,geo_ido_deg_dtm,geo_keido_deg_dtm,&
    ! &sfluxavg_msis,sflux_msis,ap_msis,tn_msis,dn_msis,tex_msis)


!DTM2020の計算では、Effect_Air/mcm-main/src/libswamif/m_dtm.f90にある
!サブルーチンget_dtm2020を使っている。これの
!第六引数は、Local time (h) [0, 24]つまり、局所時間。
    !もともとはこれ。
    ! call get_dtm2020(airdensity_gcm3, ondo_K, &
    ! &geo_koudo_km_dtm, geo_ido_deg_dtm, geo_keido_deg_dtm, &
    ! &uthour_dtm, day_dtm, f107, f107m, kps)
    !こういう風に直す。
    if (history_mlp_enabled) then
      history_mlp_features = [localhour_dtm, f107, &
        hairetsu_ap_3h(idx_3h)*(1d0-frac_3h)+hairetsu_ap_3h(idx_3h+1)*frac_3h, &
        hairetsu_ap_avg(idx_1d), sec_of_day_ut1, geo_keido_deg_dtm, &
        hairetsu_1day_sec_TCG(idx_1d), hairetsu_1day_sec_TCG(idx_1d+1), &
        hairetsu_3h_sec_TCG(idx_3h), hairetsu_3h_sec_TCG(idx_3h+1), frac_1d, frac_3h]
    end if
    call get_dtm2020(airdensity_gcm3, ondo_K, &
    &geo_koudo_km_dtm, geo_ido_deg_dtm, geo_keido_deg_dtm, &
    &localhour_dtm, day_dtm, f107, f107m, kps)


    !main.f90の時点では気づかなかった。hwm14の第一引数はyydddの形。
    !yyは20yy年、dddはその瞬間が何日目か。yyydddなのかも。1900年基準とか
    !ちゃんと理解できてない。ただ、今のhwm14はyy部分を使ってないっぽい。
    !write(*,*) "Calling hmw14..."
    call hwm14(iyd, sec, alt_km, chiri_ido_deg, chiri_keido_deg, stl_dummy_hwm, f107a_dummy_hwm, f107_dummy_hwm, ap_hwm, w)

    ! --- 3. ECEF変換 (North, East, Down -> ECEF) ---
    v_north = real(w(1), 8) ! 北向き成分 (Northward, m/s)
    v_east = real(w(2), 8) ! 東向き成分 (Eastward, m/s)

    !地理緯度、地理経度のsin,cosはgeocentric_to_geodetic2で出力させる。
    !こっちに戻ってから計算すると、またラジアンに戻す必要があって二度手間。
    ! geo_ido_rad=geo_ido_deg_msis*henkan_do_to_rad
    ! geo_keido_rad=geo_keido_deg_msis*henkan_do_to_rad

    ! sin_geo_ido=sin(geo_ido_rad)
    ! cos_geo_ido=cos(geo_ido_rad)
    ! sin_geo_keido=sin(geo_keido_rad)
    ! cos_geo_keido=cos(geo_keido_rad) 

    ! 地心座標系への変換。
    vx=-v_east*sin_geo_keido-v_north*sin_geo_ido*cos_geo_keido
    vy=v_east*cos_geo_keido-v_north*sin_geo_ido*sin_geo_keido
    vz=v_north*cos_geo_ido
    
    v_wind_ecef_msec = [vx, vy, vz]


out_rho_kgm3=airdensity_gcm3*1000.0d0!g/cm3をkg/m3に変換する。
!一定係数はDTMの全大気密度だけに適用する。温度と風速は変更しない。
if (history_mlp_enabled) then
    history_mlp_last_rho=out_rho_kgm3
    out_rho_kgm3=out_rho_kgm3*history_mlp_scale
    history_mlp_last_effective=out_rho_kgm3
else
    if (use_dtm_density_scale) out_rho_kgm3=out_rho_kgm3*dtm_density_scale_S
end if
out_v_kms=v_wind_ecef_msec*0.001d0!m/sをkm/sに換算。



end subroutine calc_rt_to_rho_v_dtm2020_hwm14






!> calc_rt_to_rho_v_nrlmsis21_hwm14で局所的な風速を0にしたもの。
!> もともとは密度と風速を別のサブルーチンにしようかと考えたけど、地理緯度などの計算を
!> 二回するか、もっと上でする必要があったので、実装の楽さを優先した。
subroutine calc_rt_to_rho_v_nrlmsis21_NoLocalWind(in_TCG_keika_sec,in_ut11,in_ut12,vec_xyz_km_ITRFTT,out_rho_kgm3,out_v_kms)

    use mod_sub_convert_UT1_to_yeardaysec, only : sub_convert_UT1_to_yeardaysec

    use msis_constants !kind=rpでも使う。
    use msis_calc!密度計算のサブルーチンmsiscalcを使う。
    
    use teisuu_EG, only : stl_dummy_hwm, f107a_dummy_hwm, f107_dummy_hwm,henkan_do_to_rad,&
    &idx_1d_min,idx_1d_max,hairetsu_1day_sec_TCG,hairetsu_F107_81avg,hairetsu_F107_obs,&
    &idx_3h_min, idx_3h_max,hairetsu_3h_sec_TCG,hairetsu_ap_avg,hairetsu_ap_3h
    
    use coord_transform_itrf_to_geo, only : geocentric_to_geodetic2_msis

    real(8), intent(in) :: in_TCG_keika_sec,in_ut11,in_ut12
    real(8), intent(in) :: vec_xyz_km_ITRFTT(1:3)
    real(8), intent(out) :: out_rho_kgm3,out_v_kms(1:3)



    !msiscalcでの入出力変数。
    real(kind=rp) :: day_msis,utsec_msis,geo_koudo_km_msis,geo_ido_deg_msis,geo_keido_deg_msis
    !real(kind=rp) :: sfluxavg_msis,sflux_msis,ap_msis(1:7)
    real(kind=rp) :: tn_msis, dn_msis(1:10),tex_msis

    integer(4) :: iyd !hwm14で使う、yyyddd形式。1900年基準。ここでは不要だけど、サブルーチンの出力なので残す。
    integer       :: day_of_year      ! 年初からの経過日数
    real(8) :: sec_of_day_ut1 !その日での経過秒(ut1)。




!瞬間値の計算。
        ! idx_1d_max, idx_3h_min 等はモジュール変数として既知とする
    ! last_idx_1d, last_idx_3h は前回呼び出し時のインデックスを保持
    integer, save :: last_idx_1d = 0!初期値を代入している。値が変わったら更新され、しかも保持される。
    integer, save :: last_idx_3h = 0
    integer       :: int_i, int_j, int_k, i_p, i_n
    real(rp)      :: frac_1d, frac_3h
    real(rp)      :: val_past, val_next

    !計算している現在時刻の直近の過去を表す引数。1日ごとと3時間ごと。
    integer :: idx_1d,idx_3h


    !地理緯度、地理経度のsin,cos。
    real(8) :: sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido


    !UT1時間を、その日がその年の中で何日目かday_of_yearと、
    !yyydddの整数iydとその日のうちの経過秒(ut1)sec_od_dayに変換する。
    !日について、day_of_yearはmsiscalcに使い、iydはhwmに使う。
     call sub_convert_UT1_to_yeardaysec(in_ut11,in_ut12, day_of_year, iyd, sec_of_day_ut1)


    !時間に関してmsiscalcに渡す変数。
    !経過日数とその日の経過秒数をrp型実数に。
    day_msis = real(day_of_year,kind=rp)
    utsec_msis = real(sec_of_day_ut1,kind=rp)






    ! !地心座標系から地理高度、緯度経度の計算。
    ! call geocentric_to_geodetic(r_km, theta_rad, phi_rad, &
    ! &geo_koudo_km_msis, geo_ido_deg_msis, geo_keido_deg_msis)



    !地理緯度、地理経度のsin,cosも返すことにした。計算スピードを上げるため。
    call geocentric_to_geodetic2_msis(vec_xyz_km_ITRFTT, &
        &geo_koudo_km_msis, geo_ido_deg_msis, geo_keido_deg_msis,&
        &sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido)

    ! sin_geo_ido=sin(geo_ido_rad)
    ! cos_geo_ido=cos(geo_ido_rad)
    ! sin_geo_keido=sin(geo_keido_rad)
    ! cos_geo_keido=cos(geo_keido_rad) 


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!↓瞬間値ここまで。!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! --- SW-ALL.csvのデータから瞬間値を得る (最適化・高精度版) ---


    ! ---------------------------------------------------------
    ! 1. 1日データのインデックス検索 (F10.7用)
    ! ---------------------------------------------------------
    ! ソルバーの逆走を考慮し、前回の1つ前から検索開始。下限idx_1d_min(-3)を下回らない
    do int_i = idx_1d_min, idx_1d_max - 1
        if (in_TCG_keika_sec >= hairetsu_1day_sec_TCG(int_i) .and. &
            in_TCG_keika_sec <  hairetsu_1day_sec_TCG(int_i+1)) then
            idx_1d = int_i
            last_idx_1d = int_i
            exit
        end if
    end do

    ! 1日値の線形補間用係数 (0.0～1.0)
    frac_1d = (in_TCG_keika_sec - hairetsu_1day_sec_TCG(idx_1d)) / &
              (hairetsu_1day_sec_TCG(idx_1d+1) - hairetsu_1day_sec_TCG(idx_1d))
    ! F10.7 補間
    !msiscalcに使う。
    sfluxavg_msis = hairetsu_F107_81avg(idx_1d) * (1.0_rp - frac_1d) + &
                    hairetsu_F107_81avg(idx_1d+1) * frac_1d
!↓20261005修正。
    !もとはこれだった。
    !sflux_msis    = hairetsu_F107_obs(idx_1d) * (1.0_rp - frac_1d) + &
    !                hairetsu_F107_obs(idx_1d+1) * frac_1d
    !次のようにした。その理由は、前日の値を取るべきだから。
    !msis_calc.F90のSFLUXにDaily F10.7 for previous dayと説明がある。
    sflux_msis    = hairetsu_F107_obs(idx_1d-1) * (1.0_rp - frac_1d) + &
                    hairetsu_F107_obs(idx_1d) * frac_1d
    !補足説明。idx_1dは、計算している今の瞬間を含む「日」が、計算開始の瞬間を含む「日」から何日後か、を
    !表している。よって、idx_1d-1を引数に持つのは「昨日」の(0時の)量。
    !hairetsu_1day_sec_TCG は、各日のUTC 0時が、計算開始の瞬間から何TCG秒の位置にあるか、の量。          
!↑20261005修正。    

    ! ---------------------------------------------------------
    ! 2. 3時間データのインデックス検索 (Ap/Kp用)
    ! ---------------------------------------------------------
    do int_j = idx_3h_min, idx_3h_max - 1
        if (in_TCG_keika_sec >= hairetsu_3h_sec_TCG(int_j) .and. &
            in_TCG_keika_sec <  hairetsu_3h_sec_TCG(int_j+1)) then
            idx_3h = int_j
            last_idx_3h = int_j
            exit
        end if
    end do


    ! 3時間値の線形補間用係数
    frac_3h = (in_TCG_keika_sec - hairetsu_3h_sec_TCG(idx_3h)) / &
              (hairetsu_3h_sec_TCG(idx_3h+1) - hairetsu_3h_sec_TCG(idx_3h))

    ! ---------------------------------------------------------
    ! 3. MSIS用 Ap(1:7) 配列の構築 (平均をとってから補間)
    ! ---------------------------------------------------------

              
    ! 現在時刻を挟む「過去側(i_p)」と「未来側(i_n)」の2地点で各Ap値を算出し、最後に補間する
    do int_k = 1, 7
        val_past = 0.0_rp
        val_next = 0.0_rp
        
        i_p = idx_3h      ! 現在のTCG秒の直前にあるUTCスロット
        i_n = idx_3h + 1  ! 現在のTCG秒の直後にあるUTCスロット

        select case (int_k)
        case (1) ! 当日平均Ap (1日データのidx_1dから取得)
            val_past = hairetsu_ap_avg(idx_1d)
            val_next = hairetsu_ap_avg(idx_1d) ! 1日の間は一定
        case (2) ! 現在の3時間値
            val_past = hairetsu_ap_3h(i_p)
            val_next = hairetsu_ap_3h(i_n)
        case (3) ! 3時間前
            val_past = hairetsu_ap_3h(i_p - 1)
            val_next = hairetsu_ap_3h(i_n - 1)
        case (4) ! 6時間前
            val_past = hairetsu_ap_3h(i_p - 2)
            val_next = hairetsu_ap_3h(i_n - 2)
        case (5) ! 9時間前
            val_past = hairetsu_ap_3h(i_p - 3)
            val_next = hairetsu_ap_3h(i_n - 3)
                        !write(*,*) "i_p-3=",i_p-3
            !write(*,*) "i_n-3=",i_n-3
        case (6) ! 12～33時間前平均 (8個の平均)
            val_past = sum(hairetsu_ap_3h(i_p-11 : i_p-4)) / 8.0_rp
            val_next = sum(hairetsu_ap_3h(i_n-11 : i_n-4)) / 8.0_rp
                        !write(*,*) "i_n-4=",i_n-4
            !write(*,*) "i_n-11=",i_n-11
        case (7) ! 36～57時間前平均 (8個の平均)
            val_past = sum(hairetsu_ap_3h(i_p-19 : i_p-12)) / 8.0_rp
            val_next = sum(hairetsu_ap_3h(i_n-19 : i_n-12)) / 8.0_rp
            !write(*,*) "i_n-19=",i_n-19
            !write(*,*) "i_n-12=",i_n-12
        end select

        ! 線形補間してMSIS用配列に格納
        ap_msis(int_k) = val_past * (1.0_rp - frac_3h) + val_next * frac_3h
    end do
!↑瞬間値ここまで。!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!


    !ここまでで、考える時刻においてcsvファイルからf10.7とapのデータは取り終えた。



    ! --- 2. モデルの実行 ---
    !print *, "Initializing MSIS 2.1..."


    !大気密度dn_msis(1)(kg/m3)の計算。
    !msisとhwmではapの配列の大きさが違う。msisはap_msis(1:7)で、
    !write(*,*) "Calling msiscalc..."
    call msiscalc(day_msis,utsec_msis,geo_koudo_km_msis,geo_ido_deg_msis,geo_keido_deg_msis,&
    &sfluxavg_msis,sflux_msis,ap_msis,tn_msis,dn_msis,tex_msis)



    out_rho_kgm3=dn_msis(1)
    out_v_kms=[0.0d0, 0.0d0, 0.0d0]!m/sをkm/sに換算。



end subroutine calc_rt_to_rho_v_nrlmsis21_NoLocalWind









!> calc_rt_to_rho_v_dtm2020_hwm14をもとに、局所風速を0にしたもの。
subroutine calc_rt_to_rho_v_dtm2020_NoLocalWind(in_TCG_keika_sec,in_ut11,in_ut12,vec_xyz_km_ITRFTT,out_rho_kgm3,out_v_kms)
    use teisuu_EG, only : use_dtm_density_scale,dtm_density_scale_S

    use mod_sub_convert_UT1_to_yeardaysec, only : sub_convert_UT1_to_yeardaysec

    use teisuu_EG, only : stl_dummy_hwm, f107a_dummy_hwm, f107_dummy_hwm,henkan_do_to_rad,&
    &idx_1d_min,idx_1d_max,hairetsu_1day_sec_TCG,hairetsu_F107_81avg,hairetsu_F107_obs,&
    &idx_3h_min, idx_3h_max,hairetsu_3h_sec_TCG,hairetsu_ap_avg,hairetsu_ap_3h,&
    &hairetsu_kp_3h

    use teisuu_EG, only : hairetsu_F107_obs_last81avg
    
    !DTM2020を実行。
    use m_dtm, only: get_dtm2020
    use coord_transform_itrf_to_geo, only : geocentric_to_geodetic2_ippan

    real(8), intent(in) :: in_TCG_keika_sec,in_ut11,in_ut12
    real(8), intent(in) :: vec_xyz_km_ITRFTT(1:3)
    real(8), intent(out) :: out_rho_kgm3,out_v_kms(1:3)


    !DTM2020での出力。
    real(8) :: airdensity_gcm3, ondo_K


    !dtm2020での入力変数。
    real(8) :: day_dtm,uthour_dtm,geo_koudo_km_dtm,geo_ido_deg_dtm,geo_keido_deg_dtm
    !real(kind=rp) :: sfluxavg_msis,sflux_msis,ap_msis(1:7)
    !real(8) :: tn_msis, dn_msis(1:10),tex_msis



        !DTM2020に代入するF10.7とKp指数。
    !f107はちょうど一日前の値、f107mは今の時刻での平均値、
    !kps(1)はちょうど3時間前の値、kps(2)は過去24時間の平均。
    real(8) :: f107,f107m,kps(1:2)

    real(8) :: sum_kp_24h!,kp_3hmae_hokan,kp_chokuzen,kp_chokuzen_no_3h_mae
    real(8) :: ap_3hmae_hokan

    !f107の計算に使う、今からちょうど24時間前の時刻についての量。
    real(8) :: tcg_sec_24h_ago,frac_1d_dtm



    !今は使わないけど、サブルーチンの出力形式にそろえるため残す。
    integer(4) :: iyd !hwm14で使う、yyyddd形式。1900年基準。

    integer       :: day_of_year      ! 年初からの経過日数
    real(8) :: sec_of_day_ut1 !その日での経過秒(ut1)。




!瞬間値の計算。
        ! idx_1d_max, idx_3h_min 等はモジュール変数として既知とする
    ! last_idx_1d, last_idx_3h は前回呼び出し時のインデックスを保持
    integer, save :: last_idx_1d = 0!初期値を代入している。値が変わったら更新され、しかも保持される。
    integer, save :: last_idx_3h = 0
    integer       :: int_i, int_j, int_k, i_p, i_n
    real(8)      :: frac_1d, frac_3h
    real(8)      :: val_past, val_next

    !計算している現在時刻の直近の過去を表す引数。1日ごとと3時間ごと。
    integer :: idx_1d,idx_3h, idx_1d_dtm

    integer, save :: last_idx_1d_dtm = -3

    !地理緯度、地理経度のsin,cos。
    real(8) :: sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido

!20261006修正。局所時刻を与えるため。
real(8) :: localhour_dtm



    !UT1時間を、その日がその年の中で何日目かday_of_yearと、
    !yyydddの整数iydとその日のうちの経過秒(ut1)sec_od_dayに変換する。
    !日について、day_of_yearはmsiscalcに使い、iydはhwmに使う。
     call sub_convert_UT1_to_yeardaysec(in_ut11,in_ut12, day_of_year, iyd, sec_of_day_ut1)


    !時間に関してdtm2020に渡す変数。
    !経過日数とその日の経過時間(秒数/3600)。
    day_dtm = real(day_of_year)
    uthour_dtm = sec_of_day_ut1/3600.0d0
    

    !地理緯度、地理経度のsin,cosも返すことにした。計算スピードを上げるため。
    call geocentric_to_geodetic2_ippan(vec_xyz_km_ITRFTT, &
        &geo_koudo_km_dtm, geo_ido_deg_dtm, geo_keido_deg_dtm,&
        &sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido)

!20261006修正。
! 地方平均太陽時 [時間]。経度は度単位、東経が正。
! moduloで結果を0以上24未満に収める。
localhour_dtm = modulo(uthour_dtm + geo_keido_deg_dtm/15.0d0, 24.0d0)




!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!↓瞬間値ここまで。!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! --- SW-ALL.csvのデータから瞬間値を得る (最適化・高精度版) ---


    ! ---------------------------------------------------------
    ! 1. 1日データのインデックス検索 (F10.7用)
    ! ---------------------------------------------------------
    ! ソルバーの逆走を考慮し、前回の1つ前から検索開始。下限idx_1d_min(-3)を下回らない
    do int_i = idx_1d_min, idx_1d_max - 1
        if (in_TCG_keika_sec >= hairetsu_1day_sec_TCG(int_i) .and. &
            in_TCG_keika_sec <  hairetsu_1day_sec_TCG(int_i+1)) then
            idx_1d = int_i
            last_idx_1d = int_i
            exit
        end if
    end do

    ! 1日値の線形補間用係数 (0.0～1.0)
    frac_1d = (in_TCG_keika_sec - hairetsu_1day_sec_TCG(idx_1d)) / &
              (hairetsu_1day_sec_TCG(idx_1d+1) - hairetsu_1day_sec_TCG(idx_1d))
    ! F10.7 補間
    !DTM2020に使う。今を中心にした81日平均値。nrlmsisではsfluxavg_msisという変数名だった。 
    !20261010修正。今までは→今を中心にした81日平均値。nrlmsisではsfluxavg_msisという変数名だった。
    !正しくは、今を中心にした81日平均ではなく過去の81日平均。
    !もともとはこうだった。       
    ! f107m= hairetsu_F107_81avg(idx_1d) * (1.0d0 - frac_1d) + &
    !                 hairetsu_F107_81avg(idx_1d+1) * frac_1d
    !次のようにする。
    f107m= hairetsu_F107_obs_last81avg(idx_1d) * (1.0d0 - frac_1d) + &
                     hairetsu_F107_obs_last81avg(idx_1d+1) * frac_1d

    !今の値はDTMでは使わない。
    ! sflux_msis    = hairetsu_F107_obs(idx_1d) * (1.0_rp - frac_1d) + &
    !                 hairetsu_F107_obs(idx_1d+1) * frac_1d

    ! --- (B) f107 (24時間前 = 1日前の瞬間値) の検索と補間 ---
    tcg_sec_24h_ago = in_TCG_keika_sec - 86400.0d0 ! 現在時刻から24時間(86400秒)巻き戻す

    do int_i = idx_1d_min, idx_1d_max - 1
        if (tcg_sec_24h_ago >= hairetsu_1day_sec_TCG(int_i) .and. &
            tcg_sec_24h_ago <  hairetsu_1day_sec_TCG(int_i+1)) then
            idx_1d_dtm = int_i
            last_idx_1d_dtm = int_i
            exit
        end if
    end do



    frac_1d_dtm = (tcg_sec_24h_ago - hairetsu_1day_sec_TCG(idx_1d_dtm)) / &
                  (hairetsu_1day_sec_TCG(idx_1d_dtm+1) - hairetsu_1day_sec_TCG(idx_1d_dtm))

    f107 = hairetsu_F107_obs(idx_1d_dtm) * (1.0d0 - frac_1d_dtm) + &
           hairetsu_F107_obs(idx_1d_dtm+1) * frac_1d_dtm


    ! ---------------------------------------------------------
    ! 2. 3時間データのインデックス検索 (Ap/Kp用)
    ! ---------------------------------------------------------
    do int_j = idx_3h_min, idx_3h_max - 1
        if (in_TCG_keika_sec >= hairetsu_3h_sec_TCG(int_j) .and. &
            in_TCG_keika_sec <  hairetsu_3h_sec_TCG(int_j+1)) then
            idx_3h = int_j
            last_idx_3h = int_j
            exit
        end if
    end do
!idx_3hは、今から見て直前の3時間値。たとえば今4時1分なら、idx_3hは3時に対応する。

    ! 3時間値の線形補間用係数
    frac_3h = (in_TCG_keika_sec - hairetsu_3h_sec_TCG(idx_3h)) / &
              (hairetsu_3h_sec_TCG(idx_3h+1) - hairetsu_3h_sec_TCG(idx_3h))


!Kpの補間を行う。

!↓20261010の修正。kpの値は、kpの線形補間を使うのではなく、apの線形補間を行い、
!それをkpに変換する必要がある。その変換サブルーチンはap2kpである。
!今回、それ用のインターフェースを作った。
!当初の計算がこれ。
! ! ① kps(1): 3時間遅れのKp
!     ! 現時刻スロット(idx_3h)の「1つ過去(3時間前)」のスロット群をベースに線形補間
!     i_p = idx_3h - 1
!     i_n = idx_3h
!     kp_chokuzen_no_3h_mae = hairetsu_kp_3h(i_p)
!     kp_chokuzen = hairetsu_kp_3h(i_n)
    
!     kp_3hmae_hokan = kp_chokuzen_no_3h_mae*(1.0d0-frac_3h)&
!     &+kp_chokuzen*frac_3h
!     kps(1) = kp_3hmae_hokan / 10.0d0 ! ★10倍整数を元のKpスケール(実数)に戻す
!これを次のようにする。
     i_p = idx_3h - 1
     i_n = idx_3h
!apで線形補間。
ap_3hmae_hokan = hairetsu_ap_3h(i_p) * (1.0d0 - frac_3h) + &
                hairetsu_ap_3h(i_n) * frac_3h
!ap2kpでkpに変換。
kps(1) = real(ap2kp(real(ap_3hmae_hokan, kind=4)), kind=8)
!↑20261010の修正。

    
    ! ② kps(2): 過去24時間のKp平均値
    ! 過去24時間(計8個分)のスロットの値を足し合わせる
    sum_kp_24h = 0.0d0
    !↓20261010の修正。もともとの式は、計算時刻を起点とした過去24時間の平均値になっていなかった。
    !ちなみに説明は、dtm2020.rstのakp(3)=mean of last 24 hoursにある。
    ! do int_k = 0, 7
    !     ! 現在時刻の直近過去スロット(idx_3h)から、7個前までの計8個を合計
    !     sum_kp_24h = sum_kp_24h + hairetsu_kp_3h(idx_3h - int_k)
    ! end do
    !そこで次のようにする。3時間ごとの帯の中で、現在時刻が占める割合frac_3hも使う。
    sum_kp_24h = sum(hairetsu_kp_3h(idx_3h-7 : idx_3h-1))& !今よりも3~21時間前の値はそのまま足す。
    &+(1.0d0 - frac_3h) * hairetsu_kp_3h(idx_3h-8)& !24時間前を含む3時間帯の値に、24時間に含まれる割合をかける。
    &+frac_3h * hairetsu_kp_3h(idx_3h)!今の3時間帯に、割合をかける。
    !↑20261010の修正。
    ! 8個分を平均し、さらに10で割ってスケールを元に戻す
    kps(2) = (sum_kp_24h / 8.0d0) / 10.0d0




!↑瞬間値ここまで。!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!


    !ここまでで、考える時刻においてcsvファイルからf10.7とapのデータは取り終えた。



    ! --- 2. モデルの実行 ---
    !print *, "Initializing MSIS 2.1..."



!DTM2020の計算では、Effect_Air/mcm-main/src/libswamif/m_dtm.f90にある
!サブルーチンget_dtm2020を使っている。これの
!第六引数は、Local time (h) [0, 24]つまり、局所時間。
    !もともとはこれ。
    ! call get_dtm2020(airdensity_gcm3, ondo_K, &
    ! &geo_koudo_km_dtm, geo_ido_deg_dtm, geo_keido_deg_dtm, &
    ! &uthour_dtm, day_dtm, f107, f107m, kps)
    !こういう風に直す。
    if (history_mlp_enabled) then
      history_mlp_features = [localhour_dtm, f107, &
        hairetsu_ap_3h(idx_3h)*(1d0-frac_3h)+hairetsu_ap_3h(idx_3h+1)*frac_3h, &
        hairetsu_ap_avg(idx_1d), sec_of_day_ut1, geo_keido_deg_dtm, &
        hairetsu_1day_sec_TCG(idx_1d), hairetsu_1day_sec_TCG(idx_1d+1), &
        hairetsu_3h_sec_TCG(idx_3h), hairetsu_3h_sec_TCG(idx_3h+1), frac_1d, frac_3h]
    end if
    call get_dtm2020(airdensity_gcm3, ondo_K, &
    &geo_koudo_km_dtm, geo_ido_deg_dtm, geo_keido_deg_dtm, &
    &localhour_dtm, day_dtm, f107, f107m, kps)




out_rho_kgm3=airdensity_gcm3*1000.0d0!g/cm3をkg/m3に変換する。
!局所風なしの場合も、局所風ありと同じ一定係数を使う。
if (history_mlp_enabled) then
    history_mlp_last_rho=out_rho_kgm3
    out_rho_kgm3=out_rho_kgm3*history_mlp_scale
    history_mlp_last_effective=out_rho_kgm3
else
    if (use_dtm_density_scale) out_rho_kgm3=out_rho_kgm3*dtm_density_scale_S
end if
out_v_kms=[0.0d0, 0.0d0, 0.0d0]!m/sをkm/sに換算。



end subroutine calc_rt_to_rho_v_dtm2020_NoLocalWind

end module mod_rt_to_air_rho_v
