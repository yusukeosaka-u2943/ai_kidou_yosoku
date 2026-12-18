!> 光圧を実装する。とりあず太陽だけ。地球の反射、地球の熱放射、月の反射は後で。
!> 地球に起因する効果がもう一個あった気がするけど。←変動の幅を勘違いしていたっぽい。
!> 光圧の計算も関数ポインターを使うことでメインプログラムにおいてonoffできるようにした。
module taiyou_fukusya_atsuryoku
    !use teisuu_hikari_atsu廃棄した。

    !use mod_sofa
    !use spice_interfaces
    implicit none
    
    !デバッグ用。
    ! integer, parameter, private :: u_ang_log = 1010
    ! character(len=*), parameter, private :: fname_ang_log = "angle_shadow_log.txt"


!> ポインターを定義するための入出力だけを定めた抽象的なサブルーチンを
!> 格納しておく抽象インターフェース。
!> インターフェースは常にimplicit noneが必要。
abstract interface
    subroutine hikariatsu_interface(val_r_km_GCRFTCG,in_TDBsp_sec, &
    &pos_now_Sun_ICRF3TDBsp, pos_now_Moon_ICRF3TDBsp, &
    &in_M_mat_GCRFTCG_to_ITRFTT, kasokudo_kms2_GCRFTCG)
    implicit none    
    real(8), intent(in) :: val_r_km_GCRFTCG(1:3)!この瞬間での人工衛星の位置。GCRFTCG。
    real(8), intent(in) :: in_TDBsp_sec!現在時刻。TDBspでの秒。
    real(8), intent(in) :: pos_now_Sun_ICRF3TDBsp(1:3)!今の太陽の位置。
    real(8), intent(in) :: pos_now_Moon_ICRF3TDBsp(1:3)!今の月の位置。影を作る。
    !GCRF→ITRF変換行列。 
    real(8), intent(in) :: in_M_mat_GCRFTCG_to_ITRFTT(1:3,1:3)
    real(8), intent(out) ::  kasokudo_kms2_GCRFTCG(1:3)
    
    end subroutine hikariatsu_interface
end interface

! 光圧用の関数ポインター。メインプログラムでセットするからsaveは不要なんだけど(プログラム終了まで残るので)、精神衛生上つけとく。
procedure(hikariatsu_interface), pointer,save :: pointer_taiyoufukusya_force => null()
!光圧を使うときはメインプログラムで
!pointer_hikariatsu_force=>keisan_sun_hikariatsu
!とし、光圧を使わないときは
!pointer_hikariatsu_force=>dummy_keisan_sun_hikariatsu
!とする。
!力を計算するときは
!call pointer_hikariatsu_force(val_r_km_GCRFTCG,in_TDBsp_sec, kasokudo_kms2_GCRFTCG)
!とする。    

!このモジュールでしか呼び出さない関数。
private :: keisuu_kage_nu
private :: func_model_nu


contains

!> 太陽輻射による光圧を考慮するかのonoffの関数ポインター分岐。
subroutine kettei_onoff_taiyoufukusya_atsu(log_taiyoufukusya)
logical, intent(in) :: log_taiyoufukusya
    
integer :: ios!デバッグ用。
if ( log_taiyoufukusya ) then
    pointer_taiyoufukusya_force=>keisan_sun_hikariatsu

! open(unit=u_ang_log, file=fname_ang_log, status='unknown', &
!         &    position='append', action='write', iostat=ios)



    else!光圧を使わないとき
    pointer_taiyoufukusya_force=>dummy_keisan_sun_hikariatsu
end if

end subroutine kettei_onoff_taiyoufukusya_atsu


!> 太陽輻射圧を考えないときのダミーサブルーチン。
subroutine dummy_keisan_sun_hikariatsu(val_r_km_GCRFTCG,in_TDBsp_sec, &
    &pos_now_Sun_ICRF3TDBsp, pos_now_Moon_ICRF3TDBsp, &
    &in_M_mat_GCRFTCG_to_ITRFTT, kasokudo_kms2_GCRFTCG)

    
    real(8), intent(in) :: val_r_km_GCRFTCG(1:3)!この瞬間での人工衛星の位置。GCRFTCG。
    real(8), intent(in) :: in_TDBsp_sec!現在時刻。TDBspでの秒。
    real(8), intent(in) :: pos_now_Sun_ICRF3TDBsp(1:3)!今の太陽の位置。
    real(8), intent(in) :: pos_now_Moon_ICRF3TDBsp(1:3)!今の月の位置。影を作る。
    !GCRF→ITRF変換行列。 
    real(8), intent(in) :: in_M_mat_GCRFTCG_to_ITRFTT(1:3,1:3)
    real(8), intent(out) :: kasokudo_kms2_GCRFTCG(1:3)


    kasokudo_kms2_GCRFTCG=0.0d0

end subroutine dummy_keisan_sun_hikariatsu



!> 太陽からの光圧の計算。物体は球体を仮定。
!> 太陽の位置は見かけの位置なので、このサブルーチン内で計算しなおす。また
!> 今の瞬間の太陽の位置は不要だけど、後で再修正する可能性があるので
!> とりあえず残しておく。
!> in_rot_mat_W_invは不要。地球楕円体はITRFTTでの定義なので。
subroutine keisan_sun_hikariatsu(val_r_km_GCRFTCG,in_TDBsp_sec, &
    &pos_now_Sun_ICRF3TDBsp, pos_now_Moon_ICRF3TDBsp, &
    &in_M_mat_GCRFTCG_to_ITRFTT, kasokudo_kms2_GCRFTCG)
    !use blas95, only : gemm
    use mod_sofa, only : iau_RXR
    use spice_interfaces, only : mxv,spkezr
    use teisuu_EG, only : pi,anzen_syahei_theta,Area_to_Mass_taiyou_m2kg_GCRFTCG,&
    &keisuu_hansya_Cr,tenmontanni_km_TCG,Psun_kgms2_TCG,&
    &para_LG,kanzen_hiru_r2_km_GCRFTCG,kanzen_yoru_r1_km_GCRFTCG,&
    &hankei_sekidou_earth_km_GCRFTCG,hankei_kyoku_earth_km_GCRFTCG


    use teisuu_EG, only : henkan_do_to_rad

    use teisuu_Stars, only : hankei_Sun_km_GCRFTCG,hankei_Moon_km_GCRFTCG

    use mod_kantan_func, only : hosei_pm1


    real(8), intent(in) :: val_r_km_GCRFTCG(1:3)!この瞬間での人工衛星の位置。GCRFTCG。
    real(8), intent(in) :: in_TDBsp_sec!現在時刻。TDBspでの秒。
    real(8), intent(in) :: pos_now_Sun_ICRF3TDBsp(1:3)!今の太陽の位置。
    real(8), intent(in) :: pos_now_Moon_ICRF3TDBsp(1:3)!今の月の位置。影を作る。
    !GCRF→ITRF変換行列。 
    real(8), intent(in) :: in_M_mat_GCRFTCG_to_ITRFTT(1:3,1:3)
    real(8), intent(out) ::  kasokudo_kms2_GCRFTCG(1:3)



    !人工衛星の位置。
    real(8) :: kyori_sat_km_GCRFTCG,hat_r_sat(1:3)

! !太陽の見かけの位置。SPKEZRで計算。
 real(8) :: lt!SPKEZRの出力。
 real(8) :: state_sun_mikake(1:6)!,r_sun_km_ICRFTDBsp(1:3)
    !太陽の位置。今の瞬間の。
real(8) :: r_sun_km_GCRFTCG(1:3),kyori_sun_km_GCRFTCG
real(8) :: hat_r_sun(1:3)

!人工衛星と見かけの太陽のなす角、完全昼の角、完全夜の角。
real(8) :: kakudo_sat_sun,kakudo_theta0,kakudo_theta1

!地球が作る影による遮蔽の割合を表す係数ν。
real(8) :: val_keisuu_nu

!見かけの太陽、人工衛星、地球重心が張る平面。
real(8) :: vec_U(1:3),vec_V(1:3),vec_Vtemp(1:3)
real(8) :: vec_MjUj(1:3),vec_MjVj(1:3)
        
!平面内での楕円のパラメーターと、長軸をx軸にするための回転角kaiten_Varphiなど。
real(8) :: daen_para_LargeA,daen_para_LargeB,daen_para_LargeC
real(8) :: kaiten_varphi,varphi_nyoro,hantei_value
real(8) :: SIphi,COphi

!解析済みの距離の式に代入するためのa,b,p,q。そして、楕円と直線が
!交わるかを判定する判別式。
real(8) :: new_small_a,new_small_b,new_small_p,new_small_q
real(8) :: hanbetsu


!回転した平面座標での太陽と人工衛星の位置。
real(8) :: pos_X1,pos_Y1,pos_X2,pos_Y2

!接地高度、GCRFTCGで計算したものをITRFTTでの長さに変換する。
real(8) :: secchi_koudo_km_GCRFTCG, secchi_koudo_km_ITRFTT

!太陽と人工衛星の相対座標。
    real(8) :: Sun_to_sat_km_GCRFTCG(1:3),kyori_Sun_to_sat_km_GCRFTCG
    real(8) :: hat_vec_Sun_to_sat(1:3)

    !月による見かけの太陽光の遮蔽の係数。
    real(8) :: keisuu_syahei_Moon
    real(8) :: Moon_to_sat_km_GCRFTCG(1:3),kyori_Moon_to_sat_km_GCRFTCG
    real(8) :: hat_vec_Moon_to_sat(1:3)
    real(8) :: hantei_cos
    real(8) :: theta_Sun,theta_Moon,val_theta!角度。
    real(8) :: temp_a,temp_alpha,temp_d
    real(8) :: val_x0,theta1,theta2

! real(8) :: mat_W(1:3,1:3)


!logical :: opened_flg!デバッグ用。


!今の瞬間における人工衛星の座標と、太陽重心の座標。
!人工衛星の位置はval_rv_GCRFTCG(1:3)!サブルーチンrhs_GCRF_TCGの引数。
kyori_sat_km_GCRFTCG=norm2(val_r_km_GCRFTCG)
!人工衛星の方向の単位ベクトル。
hat_r_sat=val_r_km_GCRFTCG/kyori_sat_km_GCRFTCG

!太陽重心の位置は、今のではなく見かけの、つまり光が届く8分少し前の座標を使う。'LT+S'。
! 輻射圧用：8分前の光が届く方向（Apparent = Light Time + Stellar Aberration）
call SPKEZR('SUN', in_TDBsp_sec, 'J2000', 'LT+S', '399', state_sun_mikake, lt)
! r_sun_km_mikake_ICRFTDBsp(1:3)=state_sun_mikake(1:3)
! r_sun_km_mikake_GCRFTCG=r_sun_km_mikake_ICRFTDBsp/(1.0d0-para_LG)  
! kyori_sun_km_mikake_GCRFTCG=norm2(r_sun_km_mikake_GCRFTCG)
! hat_r_sun=r_sun_km_mikake_GCRFTCG/kyori_sun_km_mikake



!ICRFTDBspからGCRFTCGに変換する。座標軸の回転はなかったはず。
!スケール変換。TDBspはTTと平均的には同じ。
r_sun_km_GCRFTCG(1:3)=state_sun_mikake(1:3)/(1.0d0-para_LG)
kyori_sun_km_GCRFTCG=norm2(r_sun_km_GCRFTCG)
!見かけの太陽の方向の単位ベクトル。
hat_r_sun=r_sun_km_GCRFTCG/kyori_sun_km_GCRFTCG

!太陽が今の位置でも8分前の位置でも、ここから下は変更しないで良いように
!mikakeをつけないでおく。


!太陽(見かけの位置)と人工衛星がなす角を計算し、影の係数νを計算する。
!地心から人工衛星までの距離がkyori_sat_km_GCRFTCG。
!地心から太陽までの見かけの距離がkyori_sun_km_mikake_GCRFTCG。

!地心から見た人工衛星、見かけの太陽の位置の単位ベクトルの内積を取り、逆コサインで。
kakudo_sat_sun=acos(hosei_pm1(dot_product(hat_r_sat,hat_r_sun)))


!人工衛星-地球-見かけの太陽、のなす角がこれ以下であれば完全昼。
! kakudo_theta0=acos(kanzen_hiru_r2_km_GCRFTCG/kyori_sun_km_GCRFTCG)+&
! &acos(kanzen_hiru_r2_km_GCRFTCG/kyori_sat_km_GCRFTCG)今の位置なら。
!見かけの位置なら。
kakudo_theta0=acos(kanzen_hiru_r2_km_GCRFTCG/kyori_sun_km_GCRFTCG)+&
&acos(kanzen_hiru_r2_km_GCRFTCG/kyori_sat_km_GCRFTCG)


!完全昼ならν=1。
kanzen_hiru: if ( kakudo_sat_sun<=kakudo_theta0 ) then
    val_keisuu_nu=1.0d0
    !write(*,*) "kanzen_hiru"
    
! ! ⭕ 画面標準出力の直前で、別ファイルに「時刻、閾値角度、衛星角度」を書き出す
!         inquire(unit=u_ang_log, opened=opened_flg)
!         if (opened_flg) then
!             write(u_ang_log, "(3F24.6)") in_TDBsp_sec,&
!             &kakudo_sat_sun/henkan_do_to_rad,kakudo_theta0/henkan_do_to_rad
!             flush(u_ang_log) ! 積分が途中で止まっても確実にバッファをディスクに吐き出させる
!         end if

else !完全夜または「夕方」。
kakudo_theta1=acos(kanzen_yoru_r1_km_GCRFTCG/kyori_sun_km_GCRFTCG)+&
&acos(kanzen_yoru_r1_km_GCRFTCG/kyori_sat_km_GCRFTCG)


! ! ⭕ 画面標準出力の直前で、別ファイルに「時刻、閾値角度、衛星角度」を書き出す
!         inquire(unit=u_ang_log, opened=opened_flg)
!         if (opened_flg) then
!             write(u_ang_log, "(3F24.6)") in_TDBsp_sec, &
!             & kakudo_theta1/henkan_do_to_rad, kakudo_sat_sun/henkan_do_to_rad
!             flush(u_ang_log) ! 積分が途中で止まっても確実にバッファをディスクに吐き出させる
!         end if



    !完全夜ならν=0なので、力を0にして、サブルーチンを終了する。
    kanzen_yoru: if ( kakudo_sat_sun>=kakudo_theta1 ) then
        !val_keisuu_nu=0.0d0
    kasokudo_kms2_GCRFTCG=0.0d0
    return!これ以上の計算は不要。サブルーチンを終了する。
    else!ここのelseに入るということは完全昼でも完全夜でもない。
        !地心、太陽重心の見かけの位置、人工衛星の位置、が張る平面の単位ベクトルを決める。
        !vec_Uとvec_Vである。
        vec_U=hat_r_sun
        vec_Vtemp=hat_r_sat-dot_product(hat_r_sat,hat_r_sun)*hat_r_sun
        !規格化する。
        vec_V=vec_Vtemp/norm2(vec_Vtemp)

        !GCRF系における回転楕円体の地球の軸を求める必要がある。
        !iau_c2t06aで計算するGCRF→ITRFの回転行列R_mat_GCRFTCG_to_ITRFTTと、
        !iau_pom00で計算するITRF→TIRF(中間座標系)の行列Wの逆行列rot_mat_W_invに対して、
        !Wはその転置を取ったものなので、転置を取ったうえで
        !rot_mat_W R_mat_GCRFTCG_to_ITRFTTと掛けることで
        !GCRF→TIRFの回転行列を得る。
        

        ! ! BLASのgemmを呼び出す。こっちの方が早い。
        ! !   call gemm(in_rot_mat_W_inv,in_R_mat_GCRFTCG_to_ITRFTT,mat_R_GCRFtoTIRF,&
        ! !   &transA='T')
        ! ! !転置させてW行列を作る。
        !  mat_W=transpose(in_rot_mat_W_inv)
        !  call iau_RXR(mat_W,in_M_mat_GCRFTCG_to_ITRFTT,mat_R_GCRFtoTIRF)
    
    !vec_MjUj(i)=M_{ij}U_jなどである。
    call mxv(in_M_mat_GCRFTCG_to_ITRFTT,vec_U,vec_MjUj)
    call mxv(in_M_mat_GCRFTCG_to_ITRFTT,vec_V,vec_MjVj)

    !地球の赤道半径a=hankei_sekidou_earth_km_GCRFTCGと、
    !極半径b=hankei_kyoku_earth_km_GCRFTCGを使って、UV平面での楕円の方程式を決める
    !パラメーターA,B,Cを計算する。こいつらは1/km^2の単位であり、長さの基準はGCRFTCGである。
    daen_para_LargeA=(vec_MjUj(1)**2+vec_MjUj(2)**2)/hankei_sekidou_earth_km_GCRFTCG**2&
    &+vec_MjUj(3)**2/hankei_kyoku_earth_km_GCRFTCG**2

    daen_para_LargeB=2.0d0*(vec_MjUj(1)*vec_MjVj(1)+vec_MjUj(2)*vec_MjVj(2))&
    &/hankei_sekidou_earth_km_GCRFTCG**2&
    &+2.0d0*vec_MjUj(3)*vec_MjVj(3)/hankei_kyoku_earth_km_GCRFTCG**2

    daen_para_LargeC=(vec_MjVj(1)**2+vec_MjVj(2)**2)/hankei_sekidou_earth_km_GCRFTCG**2&
    &+vec_MjVj(3)**2/hankei_kyoku_earth_km_GCRFTCG**2

        !回転角varphiを決める。
        hantei_AC: if ( daen_para_LargeA==daen_para_LargeC ) then
                hantei_B: if ( daen_para_LargeB>0.0d0 ) then
                        kaiten_varphi=pi/4.0d0
                    else if(daen_para_LargeB<0.0d0) then
                        kaiten_varphi=3.0d0*pi/4.0d0
                    else
                    write(*,*) "error A=C, B=0"
                    error stop
                end if hantei_B
            
            else!A=Cでないとき。
                !atanで\tilde{varphi}を計算する。
                varphi_nyoro=0.5d0*atan(-daen_para_LargeB/(daen_para_LargeA-daen_para_LargeC))
                
                !長軸と短軸を比較する式。
                hantei_value=daen_para_LargeB*sin(2.0d0*varphi_nyoro)&
                &-(daen_para_LargeA-daen_para_LargeC)*cos(2.0d0*varphi_nyoro)
                
                hantei_varphi: if (hantei_value>=0.0d0) then
                                    kaiten_varphi=varphi_nyoro
                                else
                                    kaiten_varphi=varphi_nyoro+pi/2.0d0
                                end if hantei_varphi    
        end if hantei_AC

        !varphiが決まったので、回転して長軸がX軸に来る楕円を得る。
        SIphi=sin(kaiten_varphi)
        COphi=cos(kaiten_varphi)

        !回転した平面でのx軸方向が長軸。長半径a。単位はkm_GCRFTCG。
        new_small_a=1.0d0/&
        &sqrt(daen_para_LargeA*COphi**2-daen_para_LargeB*COphi*SIphi+daen_para_LargeC*SIphi**2)
        !短半径b。
        new_small_b=1.0d0/&
        &sqrt(daen_para_LargeA*SIphi**2+daen_para_LargeB*COphi*SIphi+daen_para_LargeC*COphi**2)
        

!回転した平面座標での太陽の位置。
pos_X1=kyori_sun_km_GCRFTCG*COphi
pos_Y1=kyori_sun_km_GCRFTCG*SIphi
!回転した平面座標での人工衛星の座標。
pos_X2=kyori_sat_km_GCRFTCG*cos(kaiten_varphi+kakudo_sat_sun)
pos_Y2=kyori_sat_km_GCRFTCG*sin(kaiten_varphi+kakudo_sat_sun)

!(X1,Y1),(X2,Y2)を通る直線と、楕円の距離を考える。そのために、
!この直線を必要ならX,Y軸で折り返して、直線の切片が正(q>0)、傾きが非正(p<=0)になるようにする。
new_small_p=-abs((pos_Y1-pos_Y2)/(pos_X1-pos_X2))
new_small_q=abs((pos_X1*pos_Y2-pos_X2*pos_Y1)/(pos_X1-pos_X2))

                !x^2/a^2+y^2/b^2=1の楕円と、y=px+qの直線の距離を考える。
                !まずは判別式から。これが0以上の時は接地高度が0なので、νも0である。
                hanbetsu=new_small_b**2+new_small_a**2*new_small_p**2-new_small_q**2

                !接するを含めて交わるか。
                if ( hanbetsu>=0.0d0 ) then
                    !このとき接地高度0である。よって力を0にしてサブルーチンを終了する。
                    !val_keisuu_nu=0.0d0
                    kasokudo_kms2_GCRFTCG=0.0d0
                    return!これ以上の計算は不要。サブルーチンを終了する。
                else!このとき直線は地球とぶつかっていない。
                    secchi_koudo_km_GCRFTCG=&
                    &(new_small_q-new_small_a*sqrt(new_small_p**2+(new_small_b/new_small_a)**2))&
                    &/sqrt(1.0d0+new_small_p**2)
                    !あまり変化はないと思うけどITRFTTに直しておく。
                    secchi_koudo_km_ITRFTT=secchi_koudo_km_GCRFTCG*(1.0d0-para_LG)
                    !接地高度secchi_koudo_km_ITRFTTを使って、νを計算する。
                    val_keisuu_nu=keisuu_kage_nu(secchi_koudo_km_ITRFTT)
                end if

    end if kanzen_yoru
end if kanzen_hiru
!ここまでで、val_keisuu_nuの算出が完了した。

!ここまで来たということは、完全昼か夕方ということ。
!完全夜だったら力を0にしてサブルーチンを終了しているので。


    !見かけの太陽から人工衛星に向かうr_sat-r_sunの相対位置。この方向に力が働く。
    Sun_to_sat_km_GCRFTCG=val_r_km_GCRFTCG-r_sun_km_GCRFTCG
    kyori_Sun_to_sat_km_GCRFTCG=norm2(Sun_to_sat_km_GCRFTCG)

    !相対位置r_sat-r_sunの単位ベクトル。
    hat_vec_Sun_to_sat=Sun_to_sat_km_GCRFTCG/kyori_Sun_to_sat_km_GCRFTCG

    !太陽は点として扱っているので、月による遮蔽の時も、太陽の重心からのベクトルで
    !光圧がかかると考える。仮に太陽の重心が月に隠されていたとしても。
    !この、厳密には正しくない扱いについては、後々太陽を複数に分割した手法を用いることで
    !改善する(分割した場合でも区画ごとに同じ問題は起こるんだけど、重心一点よりはましでしょってこと)。
Moon_to_sat_km_GCRFTCG=val_r_km_GCRFTCG-pos_now_Moon_ICRF3TDBsp/(1.0d0-para_LG)
kyori_Moon_to_sat_km_GCRFTCG=norm2(Moon_to_sat_km_GCRFTCG)
hat_vec_Moon_to_sat=Moon_to_sat_km_GCRFTCG/kyori_Moon_to_sat_km_GCRFTCG


!太陽-人工衛星-月のなす角度thetaに対するcos thetaの値。これがある値よりも小さければ、
!人工衛星から見て太陽と月は十分離れているので、遮蔽は起こらない。
!この閾値よりも大きいときだけ、まじめに見かけの大きさも考えて遮蔽を計算する。
hantei_cos=dot_product(hat_vec_Sun_to_sat,hat_vec_Moon_to_sat)

!太陽と月の見かけの大きさには限界があるので、thetaがある値より大きい、つまりcos thetaが
!ある値より小さければ、確実に太陽と月は重なっておらず、遮蔽は起こらない。
!その閾値がanzen_syahei_thetaである。
if(hantei_cos<=anzen_syahei_theta)then
    keisuu_syahei_Moon=1.0d0!遮蔽は起こらない。
else
!ここで、まじめに考える。


    !太陽の半径/太陽までの距離から、theta_Sunを得る。
    theta_Sun=asin(hankei_Sun_km_GCRFTCG/kyori_Sun_to_sat_km_GCRFTCG)
    !月の半径/月までの距離から、theta_Moonを得る。
    theta_Moon=asin(hankei_Moon_km_GCRFTCG/kyori_Moon_to_sat_km_GCRFTCG)

    !見かけの太陽-人工衛星-月の角度。
    val_theta=acos(hosei_pm1(hantei_cos))

    !厳密な判定。
    kasanari_genmitsu: if(val_theta>= theta_Sun+theta_Moon)then
        keisuu_syahei_Moon=1.0d0
    else!重なっているので、まじめに計算する。
        temp_a=tan(theta_Sun)
        temp_alpha=tan(theta_Moon)
        temp_d=tan(val_theta)

        hantei_a_alpha_d: if (temp_a+temp_alpha<=temp_d)then
            keisuu_syahei_Moon=1.0d0
        else 
            !重なるときだけ、a,alphaの大きさを比較する。
            if (temp_a>=temp_alpha) then
                if ( 0.0d0<=temp_d .and. temp_d<=temp_a-temp_alpha ) then
                        keisuu_syahei_Moon=1.0d0-(temp_alpha/temp_a)**2
                else if (temp_a-temp_alpha<temp_d .and. temp_d<temp_a+temp_alpha)then
                        val_x0=0.5d0*(temp_a**2-temp_alpha**2+temp_d**2)/temp_d
                        theta1=acos(hosei_pm1((val_x0-temp_d)/temp_alpha))
                        theta2=acos(hosei_pm1(val_x0/temp_a))
                        keisuu_syahei_Moon=1.0d0-(temp_alpha/temp_a)**2*&
                        &(pi-theta1+sin(2.0d0*theta1)/2.0d0)/pi-&
                        &(theta2-sin(2.0d0*theta2)/2.0d0)/pi
                else
                        write(*,*) "error, a>=alpha"
                        write(*,*) "a=", temp_a
                        write(*,*) "alpha=", temp_alpha
                        write(*,*) "d=", temp_d
                        error stop
                end if
            else !a<alpha
                if ( 0.0d0<=temp_d .and. temp_d<=temp_alpha-temp_a ) then
                        !keisuu_syahei_Moon=0.0d0なので力は0であり、ここでサブルーチンを抜けられる。
                        kasokudo_kms2_GCRFTCG=0.0d0
                        return!これ以上の計算は不要。サブルーチンを終了する。
                else if (temp_alpha-temp_a<temp_d .and. temp_d<temp_alpha+temp_a)then
                        val_x0=0.5d0*(temp_a**2-temp_alpha**2+temp_d**2)/temp_d
                        theta1=acos(hosei_pm1((val_x0-temp_d)/temp_alpha))
                        theta2=acos(hosei_pm1(val_x0/temp_a))
                        keisuu_syahei_Moon=(pi-theta2+sin(2.0d0*theta2)/2.0d0)/pi-&
                        &(temp_alpha/temp_a)**2*(pi-theta1+sin(2.0d0*theta1)/2.0d0)/pi
                else 
                        write(*,*) "error, a<alpha"
                        write(*,*) "a=", temp_a
                        write(*,*) "alpha=", temp_alpha
                        write(*,*) "d=", temp_d
                        error stop
                end if
            end if
        end if hantei_a_alpha_d
    end if kasanari_genmitsu
end if

    !加速度のモデルで値を計算する。0.001d0はm/s^2をkm/s^2に変換するため。
    !時空間のスケールはGCRFTCG。
    kasokudo_kms2_GCRFTCG=keisuu_syahei_Moon*val_keisuu_nu*Psun_kgms2_TCG*&
    &keisuu_hansya_Cr*Area_to_Mass_taiyou_m2kg_GCRFTCG*&
    &(tenmontanni_km_TCG/kyori_Sun_to_sat_km_GCRFTCG)**2*hat_vec_Sun_to_sat*0.001d0

! write(*,*) abs(kasokudo_kms2_GCRFTCG)
! write(*,*) "keisuu_syahei_Moon=", keisuu_syahei_Moon
! write(*,*) "val_keisuu_nu=", val_keisuu_nu
! write(*,*) "Psun_kgms2_TCG=", Psun_kgms2_TCG
! write(*,*) "keisuu_hansya_Cr=", keisuu_hansya_Cr
! write(*,*) "Area_to_Mass_taiyou_m2kg_GCRFTCG=", Area_to_Mass_taiyou_m2kg_GCRFTCG
! write(*,*) "(tenmontanni_km_TCG/kyori_Sun_to_sat_km_GCRFTCG)**2=", (tenmontanni_km_TCG/kyori_Sun_to_sat_km_GCRFTCG)**2
! write(*,*) "hat_vec_Sun_to_sat=", norm2(hat_vec_Sun_to_sat)


end subroutine keisan_sun_hikariatsu



!> 接地高度(koudo_km)に応じて変化する、係数νの値の関数。
!> koudo_Low_km以下なら0。koudo_High_km以上なら1。モデルとして変化の余地があるのは
!> koudo_kmがこれらの間の値のとき。
pure function keisuu_kage_nu(koudo_km_ITRFTT) result(keisuu_kekka)
    use teisuu_EG, only : hantei_r_LOW_km_ITRFTT,hantei_r_HIGH_km_ITRFTT
    real(8), intent(in) :: koudo_km_ITRFTT
    real(8) :: keisuu_kekka

    
    if(koudo_km_ITRFTT<=hantei_r_LOW_km_ITRFTT)then
        keisuu_kekka=0.0d0
    else if(koudo_km_ITRFTT>=hantei_r_HIGH_km_ITRFTT)then
        keisuu_kekka=1.0d0
    else!引数を0から1の間に規格化しておく。
        keisuu_kekka=func_model_nu(&
        &(koudo_km_ITRFTT-hantei_r_LOW_km_ITRFTT)/&
        &(hantei_r_HIGH_km_ITRFTT-hantei_r_LOW_km_ITRFTT))
    end if


end function keisuu_kage_nu

!γ(d)の関数モデルをここで定義する。
!引数xは0<x<1で規格化されている。f(0)=0,f(1)=1で、単調増加関数fを定める。
pure function func_model_nu(val_x) result(kekka)
    real(8), intent(in) :: val_x
    real(8) :: kekka

    !3x^2-2x^3でとりあえずモデル化。
    kekka=3.0d0*val_x**2-2.0d0*val_x**3
    
end function func_model_nu


end module taiyou_fukusya_atsuryoku
