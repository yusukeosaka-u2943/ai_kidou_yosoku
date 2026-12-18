!> subroutines.f90のrhsだけのサブルーチン。rhsとはdxdt=fの右辺、
!> つまり力を定義するサブルーチン。出力はdxdt(1:6)。座標系はGCRF-TCG。
!> 単位はkm/s,km/s^2である。
!> subtoutines.f90の説明→test2_DOPRI853_fileout.f90のサブルーチンを別ファイルにする。
!> そのうち、これは微分方程式の定義とサブルーチンsoloutの部分。
!> 再構成のときには、rhsのサブルーチンにおいて、時間と空間の変換について必要なものを
!> 全部行っておき、回転行列もすべて書いておく。個々の力を計算する下部のサブルーチンでは、
!> そのほかのサブルーチンが参照しなくていいような独立の構成にしておく。
!> rhsの計算で都度更新し、かつ下部サブルーチンで使うものは、共通のモジュールに配置する。useするものはサブルーチン、関数ごとに定義する。
!> 共通化は原則として行わない。
module def_force_dxdt_GCRF_TCG

    implicit none

    private ! ★★★ これを追加して、内部の use StarsGravity_calc などを密閉する ★★★
    public :: rhs_GCRF_TCG ! 外部（ソルバーなど）に公開するのはこのサブルーチンだけにする

contains
    !> このmeってなんだっけ(20260130疑問)？
    !> これもコールバック関数なので、引数の増減をしてはいけない。
    !> 名前自体は変えてもいいみたい。solver%initializeの引数でfcn=の形で渡せば。
    !> 第三引数val_rvの配列の大きさは、solver%initializeの第一引数の値。
    !> この2引TCG_Timeは、計算開始tcg1_day_start, tcg2_day_startからの経過時間(s)。
    subroutine rhs_GCRF_TCG(me, TCG_keika_sec, val_rv_GCRFTCG, dxdt)

        use teisuu_EG, only : str_Sun,str_Moon,arcsec_to_radian,JulianDate_J2000,&
        &origin_ModifiedJulianDate,para_LG,para_mu_km3s2_GCRFTCG,&
        &max_nm,omega_jiten_WGS84_ITRFTT,henkan_radian_to_millisecondofarc
        !C20_J2000_eq64,keisuu_Cnm_EGM2008, keisuu_Snm_EGM2008
        !tcg1_day_start,tcg2_day_start,
        
        use dop853_module, only: dop853_class, wp => dop853_wp
        use global_data_DOPRI853  ! これで t_out_next が使えるようになる

        !CnmSnmの動的補正の関数ポインター。
        use keisan_doutekihosei_CnmSnm, only : pointer_doutekihosei_CnmSnm

        !地球の重力高次項と空気抵抗の関数ポインター。
        use mod_sub_force_EarthGravity_wind_GCRF_TCG, only : &
        & pointer_chikyuu_jyuuryoku_force,pointer_kuukiteikou_force
        
        use spice_interfaces, only : unitim,SPKEZR,mtxv,mxv


        !太陽の輻射圧。
        use taiyou_fukusya_atsuryoku, only : pointer_taiyoufukusya_force

        !一般相対論の補正。
        use hosei_ippansoutairon, only : pointer_ippansoutairon_force


        use StarsGravity_calc

        !bar{x}p,bar{y}pはm1,m2の計算に使い、m1,m2は自転軸にも使うのでkeisan_doutekihosei_CnmSnmには移動しない。
        use calc_chouseki_kotai_kyoku, only : keisan_heikin_xpyp!,&
        !&sub_calc_chouseki_kotaichikyuu, sub_calc_chouseki_kotaichikyuu_kaiyou_kyoku
        !use readCnmSnmEGM2008, only : keisuu_Cnm_EGM2008, keisuu_Snm_EGM2008←teisuu_EGに移動し、このモジュールは廃棄した。
        !use sub_chouseki_kaiyou, only : calc_chouseki_kaiyou_beta6
        !use mod_ocean_tide_class, only : buncho_zentai_jittai

        !地球重力高次項の動的補正。
        use keisan_doutekihosei_CnmSnm, only : sub_keisan_doutekihosei_CnmSnm


        use mod_albedo_force, only : pointer_albedo_force,&
        &pointer_netsuhousya_force




        !力の大きさを比較するためのデバッグ用の変数。
        use teisuu_EG, only : taihi_kasokudo_chikyuu_jyuuryoku_kms2,taihi_kasokudo_air_kms2,&
        &taihi_kasokudo_Stars_kms2,taihi_kasokudo_taiyoufukusya_kms2,&
        &taihi_kasokudo_albedo_kms2,taihi_kasokudo_netsuhousya_kms2,&
        &taihi_kasokudo_ippansoutairon_kms2,taihi_kasokudo_main_jyuuryoku_kms2


        use sub_mat_GCRFTCG_to_ITRFTT, only : mat_GCRFTCG_to_ITRFTT


        class(dop853_class), intent(inout) :: me
        real(wp), intent(in) :: TCG_keika_sec, val_rv_GCRFTCG(:)
        real(wp), intent(out) :: dxdt(:)

        !> 太陽と月と水金火木土の重力。GCRF-TCG系のXYZ。km/s^2。単位はもう一度確認し、出典を書く。
        real(wp) :: StarsForce_kms2_GCRFTCG(1:3)


        real(wp) :: dis!, dir_vec(1:3)

    !tcgからの時間スケール変化の変数。
    real(8) :: tt1,tt2,ut11,ut12,tai1,tai2!,utc1,utc2


    !spiceのTDB(ET,sec)を計算。
    real(8) :: et_sec
    real(8) :: tai_sec


    !sofaに置いていた変数を持ってきた。
    !極運動のxp,yp(ともにラジアン)と、1太陽日(length of day)のずれ(ミリutc秒)。
    real(8) :: iau_para_xp_rad, iau_para_yp_rad,iau_para_LOD_millisec



    !GCRF→ITRFの軸を合わせるための回転行列R_mat_GCRF_to_ITRF。
    !この行列は時刻に依存する。
    !これをGCRFのベクトルに作用させるとITRFのベクトルの向きに合う。
    !時間の1秒が同じでない結果として1mの定義にずれが生じる。
    !そのスケーリングはこの行列には含めない。
    !これは地球重力の高次項、空気抵抗、固体地球潮汐、太陽輻射圧で使う？。全体の把握まだ。
    real(8) :: M_mat_GCRFTCG_to_ITRFTT(1:3,1:3)


!ITRF→TIRFの変換の極運動行列Wの計算。43/179の式(5.1)に出てくるW、の逆行列であることが判明した20260531。
!ITRF→TIRFがWなので、TIRF→ITRFはWinvにしている。
!real(8) :: Winv_TIRF_to_ITRF(1:3,1:3)

!ITRFTT,GCRFTCGでの地球の自転軸の瞬間値。風速のサブルーチンから持ってきた。
real(8) :: vec_jiten_jiku_houkou_ITRFTT(1:3),vec_jiten_jiku_houkou_GCRFTCG(1:3)
!real(8) ::  vec_jiten_jiku_houkou_ITRFTT_jisaku(1:3)!地球の自転軸の値を自分で計算したもの。確認用。

    !GCRF→ITRFの変換を計算するための量。
! real(8) :: Oomoji_X,Oomoji_Y,val_s_rad,delta_X_rad,delta_Y_rad
! real(8) :: delta_XX_milliarcsec, delta_YY_milliarcsec
! real(8) :: Qinv_GCRF_to_CIRF(1:3,1:3)
! real(8) :: val_ERA_psi_rad
! real(8) :: Rinv_CIRF_to_TIRF(1:3,1:3)

!m1,m2は115/179の(7.24)。潮汐だけでなく自転軸でも使う。
real(8) :: val_m1_rad,val_m2_rad
real(8) :: val_m3_LOD!m3は地球の自転軸を計算するために使う。


!GCRFTCGでの地球重力加速度の高次項。
real(8) :: Force_EG_kms2_GCRFTCG(1:3)
!GCRFTCGでの空気抵抗による加速度。
real(8) :: Force_air_kms2_GCRFTCG(1:3)

!太陽と月の「今」の位置、速度。地球中心だからICRFっておかしいけど、軸の向きはGCRFと同じ。
!時間軸はTDBps。
real(8) :: state_Sun_ICRF3TDBsp(1:6), state_Moon_ICRF3TDBsp(1:6)

real(8) :: tof!光の移動時間。

!xp,ypの平均値115/179の(7.25)で計算する。単位ラジアン。
!now_TT_JulianYearはJ2000.0を基準にしたユリウス年。この値を持ってきたのは、
!式(6.4)での計算に使うためである。
real(8) :: now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad



!動的補正をした重力場係数。max_nmを使う問題は後で考える。
real(8) :: keisan_Cnm(2:max_nm,0:max_nm), keisan_Snm(2:max_nm,0:max_nm)


!人工衛星の位置をGCRFTCGからITRFTTに変換。
real(8) :: vec_r_ITRFTT_km(1:3),vec_r_ITRF_TCG_km(1:3)

!太陽、月の位置の瞬間値をICRF3TDBspからITRFTTに変換。
real(8) :: pos_Sun_ITRFTT_km(1:3), pos_Moon_ITRFTT_km(1:3)


        !太陽輻射圧圧による加速度。km/s^2。GCRFTCG。
        real(8) :: taiyoufukusya_kasokudo_kms2_GCRFTCG(1:3)
        !地球アルベドによる光圧。
        real(8) :: Force_albedo_kms2_GCRFTCG(1:3)
        !地球熱放射による光圧。
        real(8) :: Force_netsuhousya_kms2_GCRFTCG(1:3)
        !一般相対論補正による加速度。km/s^2。GCRFTCG。
        real(8) :: ippansoutairon_kms2_GCRFTCG(1:3)

        !摂動だけの総和。
        real(8) :: setsudou_kms2_all_GCRFTCG(1:3)




!20261009修正で追加。
real(8) :: sqrtxpyp

        !dx/dt=vの三成分はどんな力でも同じ。
        dxdt(1:3) = val_rv_GCRFTCG(4:6)


        !入力されたTCGでの経過時間(s)から、TDBでの経過時間(s)を計算する。
        !太陽、月の重力でも、地球の重力高次項でも、このTDBでの時間が必要なので、
        !ここで変換しておいて、サブルーチンに渡すことにする。
    !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!       



    !経過時間TCG_keika_time(s)に初期時刻を足して、考えている時刻でのtt1,ut1,tai,
    !xp,yp,LOD,GCRFTCG→ITRFTTの変換行列、を出力する。もともとここに書いていた処理を
    !独立させた。
    call mat_GCRFTCG_to_ITRFTT(TCG_keika_sec, &
    &tt1,tt2,ut11,ut12,tai1,tai2,&
    &iau_para_xp_rad, iau_para_yp_rad,iau_para_LOD_millisec, &
    &M_mat_GCRFTCG_to_ITRFTT)


    !spiceのTDB(ET)はIAUのTDBと微妙に違うので、sofaでの変換はしない。
    ! 3. TAI(2変数) -> SPICE用 TAI秒 (J2000基準)
    ! J2000.0 のユリウス日は 2451545.0d0 です。JulianDate_J2000という変数。
    ! SPICEの内部時計（ET）はJ2000.0を起点（0秒）としています。
    !TAIとかもJ2000.0が基準なのかは明記してないが、TDBに関しては
    !https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/FORTRAN/req/time.htmlにある。
    ! 桁落ちを最小限にするため、先に「日」の差分を取ってから秒に直します。
    tai_sec = (tai1 - JulianDate_J2000) * 86400.0d0 + tai2 * 86400.0d0

    !spiceのTDB(ET,sec)を計算するspiceの関数。
    !元関数はunitim.forにある。
    et_sec=unitim(tai_sec, 'TAI', 'TDB')


!ここまでが時間の変換の計算。



 


        !xp,ypの平均値の計算。この平均値は、81/179の(6.5)での計算と、固体地球極、海洋極の潮汐で使う。
        !さらに地球の自転軸の計算にも使うので、元の場所から少し上に移動した。   
        !bar{x}p,bar{y}pはm1,m2の計算に使い、m1,m2は自転軸にも使うのでkeisan_doutekihosei_CnmSnmには移動しない。
call keisan_heikin_xpyp(tt1, tt2, &
&now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad)



!115/179の(7.24)のm1,m2。単位はラジアン。
val_m1_rad=iau_para_xp_rad-heikin_xp_rad
val_m2_rad=-iau_para_yp_rad+heikin_yp_rad

!val_m3_LODはほぼ0であり、IERSconventionsでも0にしてよいと書いてある。
!115/179にNeglecting the variations in m3...とある。しかしあえて0にしない値をおく。
val_m3_LOD=-iau_para_LOD_millisec*0.001d0/(86400.0d0+iau_para_LOD_millisec*0.001d0)

!↓20261009修正。もともとのこの式の値は、ITRF系でのものではなかったことが判明した。
!114/179の記述ではxhat,yhat,zhatで定める座標系はたしかにITRFとは書いてない。
!軌道計算レビュー_コードと根拠付き_2026-10-07.pdfの問題4。
    ! !ITRFでの地球の自転軸。114/179にある。!ITRFTTでvec_Omega=Omega(m1,m2,1+m3)となっていて、
    ! !m1,m2,m3は非常に小さい。したがって|vec_Omega|=Omega(1+m3)を角速度の瞬間値の大きさとみなす。
    ! !そのため、軸方向の単位ベクトルは、(m1/(1+m3),m2/(1+m3),1)としておく。もちろんこれは厳密な意味で単位ベクトルに
    ! !なっていないけど、角速度の大きさをOmega(1+m3)にした結果。
    ! vec_jiten_jiku_houkou_ITRFTT(1)=val_m1_rad/(1.0d0+val_m3_LOD)
    ! vec_jiten_jiku_houkou_ITRFTT(2)=val_m2_rad/(1.0d0+val_m3_LOD)
    ! vec_jiten_jiku_houkou_ITRFTT(3)=1.0d0
!そこでどうするかというと、結局一次近似をして済ませることにした。
sqrtxpyp=1.0d0/sqrt(1.0d0+iau_para_xp_rad**2+iau_para_yp_rad**2)
vec_jiten_jiku_houkou_ITRFTT(1)=iau_para_xp_rad*sqrtxpyp
vec_jiten_jiku_houkou_ITRFTT(2)=-iau_para_yp_rad*sqrtxpyp
vec_jiten_jiku_houkou_ITRFTT(3)=1.0d0*sqrtxpyp
!↑20261009修正。

        !GCRFでの瞬間的な自転軸の向き。
        call mtxv(M_mat_GCRFTCG_to_ITRFTT, vec_jiten_jiku_houkou_ITRFTT, vec_jiten_jiku_houkou_GCRFTCG)




!太陽の位置と速度を計算する。太陽の重力、太陽輻射圧、地球アルベド、一般相対論で使う。
!地球アルベドではリアルタイムの座標はいらないんだけど。まだ残しておく。
!それぞれの摂動のonoffに関係なく計算する。条件分岐を書くほうが面倒なので。
!太陽重力だけは、他の天体と共通のサブルーチンになったのでどうしても二回計算する。
call SPKEZR(str_Sun, et_sec, 'J2000', 'NONE', 'EARTH', state_Sun_ICRF3TDBsp, tof)


!real(8) :: state_Sun_GCRFTCG(1:3)
!月は重力以外に、固体地球潮汐と、太陽輻射圧で太陽を遮る障害物として出てくる。
call SPKEZR(str_Moon, et_sec, 'J2000', 'NONE', 'EARTH', state_Moon_ICRF3TDBsp,tof)

!ITRFTTに変換する。月のITRFTTでの値はsub_calc_chouseki_kotaichikyuuでしか使わないっぽいけど、
!太陽と扱いを合わせるため。
    call mxv(M_mat_GCRFTCG_to_ITRFTT,state_Sun_ICRF3TDBsp(1:3),pos_Sun_ITRFTT_km)
    call mxv(M_mat_GCRFTCG_to_ITRFTT,state_Moon_ICRF3TDBsp(1:3),pos_Moon_ITRFTT_km)


        !ICRF3座標系(SpicetoolkitではJ2000という名前だけど、実態はJ2000ではなくICRF3)で計算される
        !天体の重力を計算する。
        !ICRF3TDBからGCRFTCGに変換してここに戻る。1引はET(SPICEのTDB)(s)に変更した。
        call calc_StarsG_GCRFTCG(et_sec, val_rv_GCRFTCG(1:3),StarsForce_kms2_GCRFTCG)
taihi_kasokudo_Stars_kms2=norm2(StarsForce_kms2_GCRFTCG)



!動的補正の入切を制御するためポインターにした。
call pointer_doutekihosei_CnmSnm(tt1,tt2,ut11,ut12,&
    &now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad, val_m1_rad,val_m2_rad, &
    & pos_Sun_ITRFTT_km, pos_Moon_ITRFTT_km, keisan_Cnm, keisan_Snm)
! call sub_keisan_doutekihosei_CnmSnm(tt1,tt2,ut11,ut12,&
!     &now_TT_JulianYear,heikin_xp_rad, heikin_yp_rad, val_m1_rad,val_m2_rad, &
!     & pos_Sun_ITRFTT_km, pos_Moon_ITRFTT_km, keisan_Cnm, keisan_Snm)


        ! 慣性系の座標val_rv_GCRFTCG(1:3)を 地球固定系の座標vec_r_ITRFTT_kmに変換
        !行列mとベクトルvをかけている、m×vという意味っぽい(エックスxではなく掛ける×)。
        call mxv(M_mat_GCRFTCG_to_ITRFTT,val_rv_GCRFTCG(1:3), vec_r_ITRF_TCG_km)
        !上の計算は軸をそろえただけなので、vec_r_ITRF_TCG_kmという妙な時空間の物差しで命名している。
        !1mの長さがこれらの座標系で違うので、スケーリングする。
        !IERS Conventions (2010).pdfの40/179、(4.15)参照。
        vec_r_ITRFTT_km=vec_r_ITRF_TCG_km*(1.0d0-para_LG)



!地球重力高次項を計算。TCG_keika_sec,tt1,tt2,ut11,ut12不要っぽい。関数ポインターにした。
call pointer_chikyuu_jyuuryoku_force( &
&M_mat_GCRFTCG_to_ITRFTT, vec_r_ITRFTT_km, keisan_Cnm,keisan_Snm,&
&Force_EG_kms2_GCRFTCG)
! call sub_force_EG_GCRFTCG( &
! &M_mat_GCRFTCG_to_ITRFTT, vec_r_ITRFTT_km, keisan_Cnm,keisan_Snm,&
! &Force_EG_kms2_GCRFTCG)
!下のは、検算のため動的補正がないCnm,Snmでの計算。20260531の実行エラーでは、
!動的エラーの計算であり得ない大きさの補正が起こっているっぽい。
!固体潮汐でPnmの掛け算をべき乗にしてた。修正した。
! call sub_force_EG_GCRFTCG( &
! &R_mat_GCRFTCG_to_ITRFTT, vec_r_ITRFTT_km, keisuu_Cnm_EGM2008,keisuu_Snm_EGM2008,&
! &Force_EG_kms2_GCRFTCG)

taihi_kasokudo_chikyuu_jyuuryoku_kms2=norm2(Force_EG_kms2_GCRFTCG)


!空気抵抗を計算。tt1,tt2は不要。関数ポインターにした。
call pointer_kuukiteikou_force(TCG_keika_sec,ut11,ut12, &
&val_m3_LOD,vec_jiten_jiku_houkou_GCRFTCG,&
&M_mat_GCRFTCG_to_ITRFTT, val_rv_GCRFTCG, vec_r_ITRFTT_km,&
&Force_air_kms2_GCRFTCG)
! call sub_force_wind_GCRFTCG(TCG_keika_sec,ut11,ut12, &
! &val_m3_LOD,vec_jiten_jiku_houkou_GCRFTCG,&
! &M_mat_GCRFTCG_to_ITRFTT, val_rv_GCRFTCG, vec_r_ITRFTT_km,&
! &Force_air_kms2_GCRFTCG)

taihi_kasokudo_air_kms2=norm2(Force_air_kms2_GCRFTCG)


        !ここで光圧による加速度を計算する。関数ポインターで定義したのでそっちに切り替える。
        !これで、光圧のonoffをメインプログラムのuse_hikariatsuで切り替えられる。
!内部では太陽の位置はGCRFTCGで扱う。
!地球楕円体の修正に伴い、引数からWinv_TIRF_to_ITRFは不要になった。
!call pointer_hikariatsu_force(val_rv_GCRFTCG(1:3),et_sec, hikari_atsu_kasokudo_kms2_GCRFTCG)
!call keisan_sun_hikariatsu(val_rv_GCRFTCG(1:3),et_sec, hikari_atsu_kasokudo_kms2_GCRFTCG)
call pointer_taiyoufukusya_force(val_rv_GCRFTCG(1:3),et_sec, &
    &state_Sun_ICRF3TDBsp(1:3), state_Moon_ICRF3TDBsp(1:3), &
    &M_mat_GCRFTCG_to_ITRFTT, &
    &taiyoufukusya_kasokudo_kms2_GCRFTCG)
   
    taihi_kasokudo_taiyoufukusya_kms2=norm2(taiyoufukusya_kasokudo_kms2_GCRFTCG)

    !地球アルベドによる光圧。
    call pointer_albedo_force(vec_r_ITRFTT_km, pos_Sun_ITRFTT_km,&
    &M_mat_GCRFTCG_to_ITRFTT, Force_albedo_kms2_GCRFTCG)
    !関数ポインターにして有無を選択できるようにした。
    ! call calc_albedo_force_kms2_GCRFTCG(vec_r_ITRFTT_km, pos_Sun_ITRFTT_km,&
    ! &M_mat_GCRFTCG_to_ITRFTT, Force_albedo_kms2_GCRFTCG)

    taihi_kasokudo_albedo_kms2=norm2(Force_albedo_kms2_GCRFTCG)


    !地球熱放射による光圧。関数ポインターにした。
    call pointer_netsuhousya_force(vec_r_ITRFTT_km, &
    &M_mat_GCRFTCG_to_ITRFTT, Force_netsuhousya_kms2_GCRFTCG)
    ! call calc_netsuhousya_force_kms2_GCRFTCG(vec_r_ITRFTT_km, &
    ! &M_mat_GCRFTCG_to_ITRFTT, Force_netsuhousya_kms2_GCRFTCG)

    taihi_kasokudo_netsuhousya_kms2=norm2(Force_netsuhousya_kms2_GCRFTCG)


!ここで、一般相対論による力の補正項を計算する。
!関数ポインターを使うことで、メインプログラムもしくは入力ファイルで
!補正のonoffができる。
!使うのは、人工衛星の位置と速度val_rv_GCRFTCG。
!太陽の位置で再度計算するので、et_secも必要。
!地球の自転軸の方向の瞬間値を使うので、(多分ここで計算している)地球重力の計算が終わってからこれを呼ぶ。
!あとあと、複数の力のサブルーチンで共通して使う値は一つのサブルーチンにまとめたほうがよさそう。
!今の段階では本当に同じ瞬間での値を使っているか明瞭じゃなくなってきてる。
call pointer_ippansoutairon_force(val_rv_GCRFTCG,&
&vec_jiten_jiku_houkou_GCRFTCG,state_Sun_ICRF3TDBsp, ippansoutairon_kms2_GCRFTCG)

taihi_kasokudo_ippansoutairon_kms2=norm2(ippansoutairon_kms2_GCRFTCG)

        dis=norm2(val_rv_GCRFTCG(1:3))
        ! !dxdt(4:6)=-(para_mu/dis**3)*val_rv(1:3)
        ! !テスト。
        ! !para_mu_km3s2_GCRFTCGは、暫定的にmod_sofaでITRFTTから変換した値を定義しておいた。
        ! dxdt(4:6)=-(para_mu_km3s2_GCRFTCG/dis**3)*val_rv_GCRFTCG(1:3)+StarsForce_kms2_GCRFTCG(1:3)&
        ! &+Force_EG_kms2_GCRFTCG(1:3)+Force_wind_kms2_GCRFTCG(1:3)+&
        ! &hikari_atsu_kasokudo_kms2_GCRFTCG(1:3)+ippansoutairon_kms2_GCRFTCG(1:3)
!力はオーダーが小さいものから足していく。摂動を全てまとめた一つの変数にして、
!最後に重力主要項を足すのもよい。例えば次のように。
        setsudou_kms2_all_GCRFTCG=ippansoutairon_kms2_GCRFTCG&
        &+Force_netsuhousya_kms2_GCRFTCG+Force_albedo_kms2_GCRFTCG&
        &+taiyoufukusya_kasokudo_kms2_GCRFTCG&
        &+Force_air_kms2_GCRFTCG&
        &+StarsForce_kms2_GCRFTCG&
        &+Force_EG_kms2_GCRFTCG

!検算と比較のために使う。
taihi_kasokudo_main_jyuuryoku_kms2=para_mu_km3s2_GCRFTCG/dis**2
        
!重力主要項は最後に足す。
        
dxdt(4:6)=setsudou_kms2_all_GCRFTCG(1:3)-(para_mu_km3s2_GCRFTCG/dis**3)*val_rv_GCRFTCG(1:3)



    end subroutine rhs_GCRF_TCG


end module def_force_dxdt_GCRF_TCG
