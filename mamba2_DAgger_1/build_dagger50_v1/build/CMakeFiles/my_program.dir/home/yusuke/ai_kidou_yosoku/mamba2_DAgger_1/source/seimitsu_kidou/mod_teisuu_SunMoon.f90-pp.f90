# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/mod_teisuu_SunMoon.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/seimitsu_kidou/mod_teisuu_SunMoon.f90"
!> mod_teisuu_temp.f90のファイル名を変えた。
!> モジュール名もteisuu_tempから変える。
module teisuu_Stars
    !use, intrinsic :: iso_fortran_env!int64,real64のため。
    implicit none
   


    !太陽と月のGM。単位系はICRF3TDBだけど、TDBの定義がIAUのものではなくSPICEのものなので、
    !TDBspとつけている。
    real(8),save,protected :: gm_Sun_ICRF3TDBsp_km3s2,gm_Moon_ICRF3TDBsp_km3s2
    !水金火木土の惑星も考える。
    real(8),save,protected :: gm_Mercury_ICRF3TDBsp_km3s2,gm_Venus_ICRF3TDBsp_km3s2,&
    &gm_Mars_ICRF3TDBsp_km3s2,gm_Jupiter_ICRF3TDBsp_km3s2,gm_Saturn_ICRF3TDBsp_km3s2


    !太陽輻射圧の月による遮蔽で使用。
    real(8),save,protected :: hankei_Sun_km_GCRFTCG,hankei_Moon_km_GCRFTCG

    !相対論効果の計算のため、GCRFTCG系での太陽の重力定数。
    real(8),save,protected :: gm_Sun_GCRFTCG_km3s2

    !太陽と月のGMをSPICEで計算したものを、SPICEで計算した地球のGMで割った値の配列。
    !固体潮汐の計算で使う。配列で与える。2が太陽、3が月。
    real(8),save,protected ::  gm_sunmoon_ratio_to_Earth(2:3)


contains
    
!> 各天体の重力定数などを計算する。
subroutine keisan_parameters_tentai()
use spice_interfaces, only : bodvcd
use teisuu_EG, only : num_Earth,num_Sun,num_Moon,num_Mercury,num_Venus,&
&num_Mars,num_Jupiter,num_Saturn,para_LG

integer :: n_dummy
    !bodvcdで天体の半径を計算するときの戻り値。3軸あるので3成分。
    real(8) :: tmp_hankei(1:3)
    integer :: dim

!GM計算時のbodvcdの引数定義に合わせた配列。
real(8) :: tmp_hairetsu(1:1)

real(8) :: earth_GM_temp!一時的な地球のGM。

    ! 4. SPICEの'BODVRD'で、PCKファイルから太陽・月のGM(単位はkm3/s2、20060325確認)を取得。
    !座標系については、ICRF3+TDBでの値である。番号と名前の対応はpck00011.tpc。
    !ただし、ここのTDBはspiceでのものであり、IAUつまりSOFAのものとは違う。
    !最後の引数が配列なので、今はtmp_hairetsu(1:1)を渡して、1成分目をGMに代入。
    call BODVCD(num_Sun,  'GM', 1, n_dummy, tmp_hairetsu)   ! 10 = SUN
    if(n_dummy /= 1)then
        write(*,*) "error, GM, sun, n_dummy=",n_dummy
        error stop
    end if
    gm_Sun_ICRF3TDBsp_km3s2=tmp_hairetsu(1)
    call BODVCD(num_Moon, 'GM', 1, n_dummy, tmp_hairetsu)  ! 301 = MOON
    if(n_dummy /= 1)then
        write(*,*) "error, GM, moon, n_dummy=",n_dummy
        error stop
    end if
    gm_Moon_ICRF3TDBsp_km3s2=tmp_hairetsu(1)


    !↑test_sungravity.f90から持ってきた、プログラムの最初に一度だけ実行するサブルーチンの分。
    !値はgm_de440.tpcにある。BODY10_GMとBODY301_GM
    write(*,*) "GM_Sun_ICRF3TDB_km3/s2=",gm_Sun_ICRF3TDBsp_km3s2
    write(*,*) "GM_Moon_ICRF3TDB_km3/s2=",gm_Moon_ICRF3TDBsp_km3s2

    !地球の重力も計算する。GMの比を計算するためだけに使う。
    call BODVCD(num_Earth, 'GM', 1, n_dummy, tmp_hairetsu)  ! 301 = MOON
    if(n_dummy /= 1)then
        write(*,*) "error, GM, Earth, n_dummy=",n_dummy
        error stop
    end if
    earth_GM_temp=tmp_hairetsu(1)
   
    !GMの値の比率。2が太陽/地球。3が月/地球。
    gm_sunmoon_ratio_to_Earth(2)=gm_Sun_ICRF3TDBsp_km3s2/earth_GM_temp
    gm_sunmoon_ratio_to_Earth(3)=gm_Moon_ICRF3TDBsp_km3s2/earth_GM_temp




!太陽と月は半径も計算する。太陽輻射圧とその月による遮蔽で使う。
!3軸ごとの成分の半径が返ってくる。太陽はほぼ真球なので、1成分目でよい。
!月は、とりあえず三軸全部の平均にしておく。
call bodvcd(num_Sun, 'RADII', 3, dim, tmp_hankei)
!dimには3が戻ってくるはず。
if(dim /= 3)then
    write(*,*) "error bodvcd sun, dim=", dim
    error stop
end if
hankei_Sun_km_GCRFTCG=tmp_hankei(1)/(1.0d0-para_LG)
call bodvcd(num_Moon, 'RADII', 3, dim, tmp_hankei)
!dimには3が戻ってくるはず。
if(dim /= 3)then
    write(*,*) "error bodvcd moon, dim=", dim
    error stop
end if
hankei_Moon_km_GCRFTCG=(tmp_hankei(1)+tmp_hankei(2)+tmp_hankei(3))/3.0d0/(1.0d0-para_LG)

!惑星も計算する。例えばMars barycenterは衛星も含めた重心という意味。火星の重心系は
!4で、火星単体は499であるpck00011.tpc。
!今回は重心でGMを求めるので、重力の計算での座標も重心の座標を求める。
call BODVCD(num_Mercury,  'GM', 1, n_dummy, tmp_hairetsu)   ! 1=水星(重心だけど衛星ないので水星そのもの)
    if(n_dummy /= 1)then
        write(*,*) "error, GM, mercury, n_dummy=",n_dummy
        error stop
    end if
    gm_Mercury_ICRF3TDBsp_km3s2=tmp_hairetsu(1)

call BODVCD(num_Venus,  'GM', 1, n_dummy, tmp_hairetsu)   ! 2=金星(重心)
    if(n_dummy /= 1)then
        write(*,*) "error, GM, venus, n_dummy=",n_dummy
        error stop
    end if
    gm_Venus_ICRF3TDBsp_km3s2=tmp_hairetsu(1)

call BODVCD(num_Mars,  'GM', 1, n_dummy, tmp_hairetsu)   ! 4=火星重心
    if(n_dummy /= 1)then
        write(*,*) "error, GM, mars, n_dummy=",n_dummy
        error stop
    end if
    gm_Mars_ICRF3TDBsp_km3s2=tmp_hairetsu(1)

call BODVCD(num_Jupiter,  'GM', 1, n_dummy, tmp_hairetsu)   ! 5=木星重心
    if(n_dummy /= 1)then
        write(*,*) "error, GM, jupiter, n_dummy=",n_dummy
        error stop
    end if
    gm_Jupiter_ICRF3TDBsp_km3s2=tmp_hairetsu(1)

call BODVCD(num_Saturn,  'GM', 1, n_dummy, tmp_hairetsu)   ! 6=土星重心
    if(n_dummy /= 1)then
        write(*,*) "error, GM, saturn, n_dummy=",n_dummy
        error stop
    end if
    gm_Saturn_ICRF3TDBsp_km3s2=tmp_hairetsu(1)


!変換が正しいのかは確認する。相対論効果で計算するので、あらかじめ変換して格納しておく。
gm_Sun_GCRFTCG_km3s2=gm_Sun_ICRF3TDBsp_km3s2/(1.0d0-para_LG)


    
end subroutine keisan_parameters_tentai


end module teisuu_Stars
