# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/henkan_rthetaphi_to_geo_for_tougou.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/Effect_Air/henkan_rthetaphi_to_geo_for_tougou.f90"
!> ITRFTTの地心座標系のr(km),theta(rad),phi(rad)から
!> 地理高度(km)、地理緯度(deg)、地理経度(deg)を計算する
!> サブルーチンのたたき台。
module coord_transform_itrf_to_geo
    implicit none
    
contains

    !> geocentric_to_geodeticの引数を変更。最初の引数を地心座標系のxyz座標にした。
    !> また、一つのベクトルとして渡すことにした。旧版は球座標だった。
    !> このプログラムでは地理緯度、地理経度を°で返すけど、あとでsin,cosの値が必要。
    !> そのため呼び出し元でラジアンに戻してsin,cosにしている。ここでの計算ではラジアンで求まるので、
    !> ここでsin,cosを計算しておく。
    !> rpという型を使っているので、msis用であると名前に明記した。
    subroutine geocentric_to_geodetic2_msis(vec_xyz_km, &
        &koudo_km, geo_ido_deg, geo_keido_deg,&
        &sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido)
            !use teisuu_air
        use msis_constants, only : rp!kind=rpに使う。
        use teisuu_EG, only : pi,a_km_WGS84_ITRFTT,nijyou_1e
        ! 入力: x_km,y_km,z_knm(km)は地心座標系ITRFTTでの直角座標の値。
        !theta_rad(rad:余緯度)は不使用。
        !phi_rad(rad:経度)は変換でも使うので、ここで計算する。
        ! 出力: koudo_km(km:地理高度), geo_ido_deg(deg:地理緯度), geo_keido_deg(deg:地理経度)は
        !地理高度、地理緯度、地理経度。
        real(8), intent(in)  :: vec_xyz_km(1:3)
        real(kind=rp), intent(out) :: koudo_km, geo_ido_deg, geo_keido_deg
        real(8), intent(out) :: sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido!地理緯度、地理経度のsin,cos。

        real(8) :: rho, geo_ido_rad, geo_ido_old, Bouyuu_kyokuritsuhankei_N_phi, sin_phi, cos_phi
        integer :: int_geo_ido

        real(8) :: phi_rad!地心座標系での経度(rad)。


        ! ! 1. 球座標からECEF直交座標 (X, Y, Z) へ変換
        ! ! ※ thetaは天頂角、phiは方位角。
        ! x = r_km * sin(theta_rad) * cos(phi_rad)
        ! y = r_km * sin(theta_rad) * sin(phi_rad)
        ! z = r_km * cos(theta_rad)

        !x,yを使った球座標の方位角phi_radの計算。
        !atan2(y,x)はy/xの逆正接だけど、符号によって-piからpiまでの値で変える。
        !20261007修正。x=y=0を回避。
        !phi_rad=atan2(vec_xyz_km(2), vec_xyz_km(1))
! 極軸上では経度を便宜的に0とする。
if (vec_xyz_km(1) == 0.0d0 .and. vec_xyz_km(2) == 0.0d0) then
    phi_rad = 0.0d0
else
    phi_rad = atan2(vec_xyz_km(2), vec_xyz_km(1))
end if

        !地理経度と方位角は同じ値である。ラジアンから度に変換。
        geo_keido_deg = phi_rad * 180.0d0 / pi
        if (geo_keido_deg > 180.0d0) geo_keido_deg = geo_keido_deg - 360.0d0

        ! 3. 緯度と高度の計算 (反復法: Bowringの簡略法または標準的な反復)
        rho = sqrt(vec_xyz_km(1)**2 + vec_xyz_km(2)**2)

        !反復の初期値。もし地理高度0なら、この値が地理緯度になる。少々高度があっても
        !そんなに地理緯度が変わる訳じゃないので、この値から出発するとよい。
        !ただし、別にこの値から出発しなくても反復での極限値は同じである。
        geo_ido_rad = atan2(vec_xyz_km(3), rho * (1.0d0 - nijyou_1e))
        
        !反復の精度を理解できれば、適当な数反復させて、ifを書かずに処理できる気がする。
        ! 5回程度の反復で十分な精度（mm以下）に収束する。
        !縮小写像の定理より、x=f(x)でx_{n+1}=f(x_n)として点列x_nを作ると、
        !x_nは唯一の不動点に収束する。
        search_geo_ido : do int_geo_ido = 1, 10
            sin_phi = sin(geo_ido_rad)
            Bouyuu_kyokuritsuhankei_N_phi = a_km_WGS84_ITRFTT / sqrt(1.0d0 - nijyou_1e * sin_phi**2) ! 卯酉線曲率半径
            geo_ido_old = geo_ido_rad!今の値を、参照用に残す。
            !反復した次の値を計算する。今rho>=0であり、phiの値は(-pi/2,pi/2)なので
            !atan2を使わなくてもatanで十分である。しかしあえてatan2を使うのは、
            !rho=0になったときにpm pi/2を返すようにするため。もしatanだと1/0の形でエラーになる。
            geo_ido_rad = atan2(vec_xyz_km(3) + nijyou_1e * Bouyuu_kyokuritsuhankei_N_phi * sin_phi, rho)
            
            !-15でもいいかもしれないけど。その辺の精度信頼してない。
            if (abs(geo_ido_rad - geo_ido_old) < 1.0d-14) exit
        end do search_geo_ido
        if(int_geo_ido>=10)then
            write(*,*) "error, syuusoku bad geo_ido"
            error stop
        end if

        !反復確認用。
        sin_phi=sin(geo_ido_rad)
        cos_phi=cos(geo_ido_rad)
        Bouyuu_kyokuritsuhankei_N_phi = a_km_WGS84_ITRFTT / sqrt(1.0d0 - nijyou_1e * sin_phi**2)
        !write(*,*) "gosa=", tan(geo_ido_rad)-(vec_xyz_km(3) + E2 * n_phi * sin_phi)/rho


        ! 4. 結果の代入
        geo_ido_deg=geo_ido_rad*180.0d0/pi  ! 地理緯度 (deg)
        !20261007修正。この式だと、rho,cosがともに0に近いとき、つまり極軸の真上近傍にいるときに計算が不安定になる。
        !koudo_km=rho/cos(geo_ido_rad)-Bouyuu_kyokuritsuhankei_N_phi ! 地理高度 (km)
        !そこで次の式に変更。
        koudo_km=rho*cos_phi+vec_xyz_km(3)*sin_phi-Bouyuu_kyokuritsuhankei_N_phi*(1.0d0-nijyou_1e*sin_phi**2) ! 地理高度 (km)


        
        !地理緯度、地理経度のsin,cos。
        sin_geo_ido=sin_phi!sin(geo_ido_rad)
        cos_geo_ido=cos_phi!cos(geo_ido_rad)
        sin_geo_keido=sin(phi_rad)
        cos_geo_keido=cos(phi_rad)



    end subroutine geocentric_to_geodetic2_msis



    !> msisに限らず使えるように、rpという型定義を抜きにして全部倍精度のしたもの。
    subroutine geocentric_to_geodetic2_ippan(vec_xyz_km, &
        &koudo_km, geo_ido_deg, geo_keido_deg,&
        &sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido)

        use teisuu_EG, only : pi,a_km_WGS84_ITRFTT,nijyou_1e
        ! 入力: x_km,y_km,z_knm(km)は地心座標系ITRFTTでの直角座標の値。
        !theta_rad(rad:余緯度)は不使用。
        !phi_rad(rad:経度)は変換でも使うので、ここで計算する。
        ! 出力: koudo_km(km:地理高度), geo_ido_deg(deg:地理緯度), geo_keido_deg(deg:地理経度)は
        !地理高度、地理緯度、地理経度。
        real(8), intent(in)  :: vec_xyz_km(1:3)
        real(8), intent(out) :: koudo_km, geo_ido_deg, geo_keido_deg
        real(8), intent(out) :: sin_geo_ido,cos_geo_ido,sin_geo_keido,cos_geo_keido!地理緯度、地理経度のsin,cos。

        real(8) :: rho, geo_ido_rad, geo_ido_old, Bouyuu_kyokuritsuhankei_N_phi, sin_phi,cos_phi
        integer :: int_geo_ido

        real(8) :: phi_rad!地心座標系での経度(rad)。


        ! ! 1. 球座標からECEF直交座標 (X, Y, Z) へ変換
        ! ! ※ thetaは天頂角、phiは方位角。
        ! x = r_km * sin(theta_rad) * cos(phi_rad)
        ! y = r_km * sin(theta_rad) * sin(phi_rad)
        ! z = r_km * cos(theta_rad)

        !x,yを使った球座標の方位角phi_radの計算。
        !atan2(y,x)はy/xの逆正接だけど、符号によって-piからpiまでの値で変える。
        !20261007修正。x=y=0を回避。
        !phi_rad=atan2(vec_xyz_km(2), vec_xyz_km(1))
! 極軸上では経度を便宜的に0とする。
if (vec_xyz_km(1) == 0.0d0 .and. vec_xyz_km(2) == 0.0d0) then
    phi_rad = 0.0d0
else
    phi_rad = atan2(vec_xyz_km(2), vec_xyz_km(1))
end if

        !地理経度と方位角は同じ値である。ラジアンから度に変換。
        geo_keido_deg = phi_rad * 180.0d0 / pi
        if (geo_keido_deg > 180.0d0) geo_keido_deg = geo_keido_deg - 360.0d0

        ! 3. 緯度と高度の計算 (反復法: Bowringの簡略法または標準的な反復)
        rho = sqrt(vec_xyz_km(1)**2 + vec_xyz_km(2)**2)

        !反復の初期値。もし地理高度0なら、この値が地理緯度になる。少々高度があっても
        !そんなに地理緯度が変わる訳じゃないので、この値から出発するとよい。
        !ただし、別にこの値から出発しなくても反復での極限値は同じである。
        geo_ido_rad = atan2(vec_xyz_km(3), rho * (1.0d0 - nijyou_1e))
        
        !反復の精度を理解できれば、適当な数反復させて、ifを書かずに処理できる気がする。
        ! 5回程度の反復で十分な精度（mm以下）に収束する。
        !縮小写像の定理より、x=f(x)でx_{n+1}=f(x_n)として点列x_nを作ると、
        !x_nは唯一の不動点に収束する。
        search_geo_ido : do int_geo_ido = 1, 10
            sin_phi = sin(geo_ido_rad)
            Bouyuu_kyokuritsuhankei_N_phi = a_km_WGS84_ITRFTT / sqrt(1.0d0 - nijyou_1e * sin_phi**2) ! 卯酉線曲率半径
            geo_ido_old = geo_ido_rad!今の値を、参照用に残す。
            !反復した次の値を計算する。今rho>=0であり、phiの値は(-pi/2,pi/2)なので
            !atan2を使わなくてもatanで十分である。しかしあえてatan2を使うのは、
            !rho=0になったときにpm pi/2を返すようにするため。もしatanだと1/0の形でエラーになる。
            geo_ido_rad = atan2(vec_xyz_km(3) + nijyou_1e * Bouyuu_kyokuritsuhankei_N_phi * sin_phi, rho)
            
            !-15でもいいかもしれないけど。その辺の精度信頼してない。
            if (abs(geo_ido_rad - geo_ido_old) < 1.0d-14) exit
        end do search_geo_ido
        if(int_geo_ido>=10)then
            write(*,*) "error, syuusoku bad geo_ido"
            error stop
        end if

        !反復確認用。
        sin_phi=sin(geo_ido_rad)
        cos_phi=cos(geo_ido_rad)
        Bouyuu_kyokuritsuhankei_N_phi = a_km_WGS84_ITRFTT / sqrt(1.0d0 - nijyou_1e * sin_phi**2)
        !write(*,*) "gosa=", tan(geo_ido_rad)-(vec_xyz_km(3) + E2 * n_phi * sin_phi)/rho


        ! 4. 結果の代入
        geo_ido_deg=geo_ido_rad*180.0d0/pi  ! 地理緯度 (deg)
        !20261007修正。この式だと、rho,cosがともに0に近いとき、つまり極軸の真上近傍にいるときに計算が不安定になる。
        !koudo_km=rho/cos(geo_ido_rad)-Bouyuu_kyokuritsuhankei_N_phi ! 地理高度 (km)
        !そこで次の式に変更。
        koudo_km=rho*cos_phi+vec_xyz_km(3)*sin_phi-Bouyuu_kyokuritsuhankei_N_phi*(1.0d0-nijyou_1e*sin_phi**2) ! 地理高度 (km)


        !地理緯度、地理経度のsin,cos。
        sin_geo_ido=sin_phi!sin(geo_ido_rad)
        cos_geo_ido=cos_phi!cos(geo_ido_rad)
        sin_geo_keido=sin(phi_rad)
        cos_geo_keido=cos(phi_rad)



    end subroutine geocentric_to_geodetic2_ippan


end module coord_transform_itrf_to_geo
