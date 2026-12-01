cmake_minimum_required(VERSION 3.15)

# VS Code / CMake Tools がコンパイラを見失うのを防ぐための設定
# if(NOT CMAKE_Fortran_COMPILER)
#     set(CMAKE_Fortran_COMPILER ifx)
# endif()

if(NOT CMAKE_Fortran_COMPILER)
    find_program(IFX_PATH ifx)
    if(IFX_PATH)
        set(CMAKE_Fortran_COMPILER ${IFX_PATH})
    else()
        set(CMAKE_Fortran_COMPILER ifx)
    endif()
endif()

project(test_Pnm LANGUAGES Fortran)

if(CMAKE_Fortran_COMPILER_ID STREQUAL "Intel" OR CMAKE_Fortran_COMPILER_ID STREQUAL "IntelLLVM")
# --- プリプロセッサ(fpp)を有効にする設定 ---
    add_compile_options(/fpp)

#simple属性を理解できるために。F2023の機能を全部使うためのオプション。
#これでもsimpleうまく読み込めないから使わないでおく。
#add_compile_options(/stand:f23)

#この二つのオプションを有効にしておくと、静的リンクができるのでexeを動かしても動く。
#誰かにexeを渡すとき用。デバッグ時は無効のままにしておいていい。
# =================================================================
# $2728【DLLエラー対策】Intelの実行時ライブラリを静的リンク（exeに内包）する設定
#これで実行ファイルを移動させても動く。
# =================================================================
   add_compile_options(/libs:static)
   add_link_options(/libs:static)
# =================================================================



# リリース（高速化）設定
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(
            /O2           # とりあえず最適化
            /QxHost       # 実行マシンのCPU命令セット(AVX-512等)を最大限活用
            /fp:fast      # 計算速度優先（厳密な精度を優先→/fp:precise）
        )
        # リンク時最適化（プログラム全体を最適化）
        add_compile_options(/Qipo)
        add_link_options(/Qipo)
    # デバッグ設定（これまでの設定を保持）
    else()
        add_compile_options(
        /debug:full   # デバッグ情報を完全に生成（行番号や変数情報を保持）
        /Od           # 最適化を無効化（コードを書き換えず、デバッグしやすくする）
        /fp:strict    # 数学計算の厳密性を保持（acos等のエラー検知に必須）
        /check:all    # 実行時に配列境界外参照や未初期化変数を全チェック
        /traceback    # エラー発生時にファイル名や行番号の履歴を表示
        /fpe:0        # 無効な演算（NaN発生等）が発生した瞬間に即停止させる
        /warn:all     # コンパイル時にすべての警告を表示
           )
        # 実行時にNaN停止の設定を反映させるためにリンクオプションも追加
        add_link_options(/fpe:0 /traceback)
    endif()
endif()

message(STATUS "Fortran compiler ID: ${CMAKE_Fortran_COMPILER_ID}")



#MKLを使うかどうかを設定。ONの時は使う。OFFの時は使わない。
option(USE_MKL "Use Intel MKL libraries" ON)


# ${CMAKE_CURRENT_SOURCE_DIR}は、CMakeLists.txtがある場所。通常はメインプログラムがある場所。
# ${CMAKE_CURRENT_BINARY_DIR}はcmake ..(ビルドの前に設定する操作)でMakefileができる場所。通常はbuild。


# DOPRI853に関するソースファイル。
set(DOPRI853_SOURCES 
    ${CMAKE_CURRENT_SOURCE_DIR}/../DOPRI853import/mod_def_force_dxdt.f90
    ${CMAKE_CURRENT_SOURCE_DIR}/../DOPRI853import/mod_def_solout.f90
    ${CMAKE_CURRENT_SOURCE_DIR}/../DOPRI853import/mod_global_data_DOPRI853.f90
    ${CMAKE_CURRENT_SOURCE_DIR}/../DOPRI853import/mod_sub_DOPRI853.f90
    ${CMAKE_CURRENT_SOURCE_DIR}/../DOPRI853import/dop853_module.F90
)

#太陽と月の影響のソースファイル。
set(SUNMOON_SOURCES
${CMAKE_CURRENT_SOURCE_DIR}/../J2000_SunMoon/sub_SunMoonGravity.f90
)

#地球の重力のソースファイル。
set(EARTHGRAVITY_SOURCES
${CMAKE_CURRENT_SOURCE_DIR}/../kidou_earthgravity/mod_sub_force_for_tougou.f90
${CMAKE_CURRENT_SOURCE_DIR}/../kidou_earthgravity/mod_teigi_hensuu_for_tougou.f90
${CMAKE_CURRENT_SOURCE_DIR}/../kidou_earthgravity/sub_Pnm.f90
${CMAKE_CURRENT_SOURCE_DIR}/../kidou_earthgravity/sub_kantan.f90
${CMAKE_CURRENT_SOURCE_DIR}/../kidou_earthgravity/mod_henkan_rv_kp6_re.f90
${CMAKE_CURRENT_SOURCE_DIR}/../kidou_earthgravity/sub_Pnm_nm_dake.f90
)

#空気抵抗のソースファイル。
set(AIR_RESIST_SOURCES 
${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/henkan_rthetaphi_to_geo_for_tougou.f90
${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mod_sub_convert_UT1_to_yeardaysec.f90
${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mod_sub_wind_initial.f90
#${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mod_teisuu_kyoutuu_for_tougou.f90
${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/sub_rt_to_air_rho-v_for_tougou.f90
)

# --- 1. NRLMSISE-2.1 ソースリスト ---
#   nrlmsis2.1/msis_gtd8d.F90#これは次から消す。
set(MSIS_SOURCES 
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/nrlmsis2.1/msis_constants.F90
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/nrlmsis2.1/msis_utils.F90
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/nrlmsis2.1/msis_init.F90
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/nrlmsis2.1/msis_dfn.F90
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/nrlmsis2.1/msis_gfn.F90
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/nrlmsis2.1/msis_tfn.F90
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/nrlmsis2.1/msis_calc.F90
)



# --- 2. HWM14 ソースリスト ---
# リストにある通り hwm14.f90 を指定します
set(HWM_SOURCES 
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/HWM14/hwm14.f90
)

#csv読み取りに関するソースリスト。
set(SOLMAG_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/SolarWind_GeoMag/keisan_day.f90
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/SolarWind_GeoMag/sub_read_swallcsv.f90
)

#DTM2020の簡易版を実行するためのソースリスト。
set(DTM2020_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mcm-main/src/libswamif/dtm2020_F107_Kp-subr_MCM.f90
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mcm-main/src/libswamif/dtm2020_sigma_function.f90
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mcm-main/src/libswamif/m_dtm.f90
    # ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mcm-main/src/libswamif/m_interp.f90
    # ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mcm-main/src/libswamif/m_mcm.f90
    # ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mcm-main/src/libswamif/m_um.f90
)

#${CMAKE_CURRENT_SOURCE_DIR}はcmakelists.txtがある場所。
#SOFAサブルーチン。

###################################################################
#SOFAの静的ライブラリを作る。sofa_legacy.lib
# --- 1. SOFAのレガシーソース (*.for) だけを抽出 ---
file(GLOB SOFA_FOR_FILES "${CMAKE_CURRENT_SOURCE_DIR}/../sofa/20231011/f77/src/*.for")

# --- 2. *.for だけから静的ライブラリ (sofa_legacy.lib) を作成 ---
add_library(sofa_legacy STATIC ${SOFA_FOR_FILES})

# SOFA本体には、デバッグ時でも「お節介な警告」や「厳格な実行時チェック」を適用しない
# sofa_legacy ( *.for ) だけに適用する設定
if(MSVC)
    target_compile_options(sofa_legacy PRIVATE 
        "/warn:none"
        "/check:none"
        "/diag-disable:8889"
        
        # --- 名前解決の強制設定 ---
        #"/names:uppercase"     # ライブラリ内の名前をすべて大文字にする
        #"/assume:nounderscore"  # アンダースコアを付けない
        #"/real-size:64"   # SOFA内の全実数を8バイトに固定
    )
endif()
###################################################################

set(SOFA_SOURCES
${CMAKE_CURRENT_SOURCE_DIR}/../sofa/eopdataclass.f90
${CMAKE_CURRENT_SOURCE_DIR}/../sofa/mod_sub_utc_to_tcg.f90
${CMAKE_CURRENT_SOURCE_DIR}/../sofa/module_sofa.f90
)


#統合プログラム。
set(MAIN_SOURCES 
${CMAKE_CURRENT_SOURCE_DIR}/kidoukeisan_tougou.f90 
${CMAKE_CURRENT_SOURCE_DIR}/mod_teisuu_SunMoon.f90 
${CMAKE_CURRENT_SOURCE_DIR}/mod_interface_spicelib.f90 
${CMAKE_CURRENT_SOURCE_DIR}/mod_sub_force_EarthGravity_wind_J2000.f90
#${CMAKE_CURRENT_SOURCE_DIR}/mod_hensuu_kyoutsuu.f90
${CMAKE_CURRENT_SOURCE_DIR}/mod_setsudou_ippansoutairon.f90
#${CMAKE_CURRENT_SOURCE_DIR}/read_CnmSnm_EGM2008.f90
${CMAKE_CURRENT_SOURCE_DIR}/henkan_kp6_to_rv.f90
${CMAKE_CURRENT_SOURCE_DIR}/sub_mat_GCRFTCG_to_ITRFTT.f90
)

set(LIGHTFORCE_SOURCES
${CMAKE_CURRENT_SOURCE_DIR}/../hikari_atsuryoku/hikari_atsu.f90
#${CMAKE_CURRENT_SOURCE_DIR}/../hikari_atsuryoku/mod_hikari_atsu.f90
${CMAKE_CURRENT_SOURCE_DIR}/../hikari_atsuryoku/mod_sub_albedo_sekigai.f90
)

set(CHOUSEKI_SOURCES
${CMAKE_CURRENT_SOURCE_DIR}/../Chouseki/chouseki_doutekihosei_kotai_kyoku_EG.f90
${CMAKE_CURRENT_SOURCE_DIR}/../Chouseki/chouseki_kaiyou.f90
${CMAKE_CURRENT_SOURCE_DIR}/../Chouseki/yomikomi_data_kaiyou_chyouseki.f90
${CMAKE_CURRENT_SOURCE_DIR}/../Chouseki/sub_onoff_doutekihosei_CnmSnm.f90
)


# --- 全ソースを一つのリストに集約 ---
set(ALL_SRCS
    ${DOPRI853_SOURCES}
    ${MAIN_SOURCES}
    ${SUNMOON_SOURCES}
    ${EARTHGRAVITY_SOURCES}
    ${AIR_RESIST_SOURCES}
    ${SOLMAG_SOURCES}
    ${MSIS_SOURCES}
    ${HWM_SOURCES}
    ${SOFA_SOURCES}
    ${LIGHTFORCE_SOURCES}
    ${CHOUSEKI_SOURCES}
    ${DTM2020_SOURCES}
)

# デバッグ表示：これで空かどうかがターミナルに表示されます
#これは上のリストに含まれているファイルの名前を全部表示するだけで、足りないものを
#指摘するわけではないので、あまり意味がない。
#message(STATUS "CHECK: ALL_SRCS content = ${ALL_SRCS}")

#↓リストにあるファイルが実際になければそのリストを表示してビルドを止める。
# 不足しているファイルを溜めておく変数
set(MISSING_FILES "")

foreach(src_file IN LISTS ALL_SRCS)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" AND NOT EXISTS "${src_file}")
        # 見つからないファイルの名前をリストに追加していく
        list(APPEND MISSING_FILES "${src_file}")
    endif()
endforeach()

# 1つでも見つからないファイルがあった場合、ここでまとめて表示して止める
if(MISSING_FILES)
    # リストの区切り（セミコロン）を改行に変換して見やすくする
    string(REPLACE ";" "\n  - " DISPLAY_MISSING "${MISSING_FILES}")
    
    message(FATAL_ERROR "
============================================================
【ビルドエラー】必要なソースファイルが見つかりません！
以下のファイルが行方不明です。配置やスペルを確認してください：

  - ${DISPLAY_MISSING}
============================================================
")
endif()

message(STATUS "CHECK: 全てのソースファイルの存在を確認しました。")
#↑リストにあるファイルが実際になければそのリストを表示してビルドを止める。





# 実行ファイルの作成（引数は一つだけ）
add_executable(my_program ${ALL_SRCS})

#↓20261007修正。
# max_nm <= 200での作業配列に余裕を持たせる。スタックを16MiBに設定する。
target_link_options(my_program PRIVATE "LINKER:/STACK:16777216")

# add_executable(my_program ${DOPRI853_SOURCES} ${MAIN_SOURCES} ${SUNMOON_SOURCES} 
# ${EARTHGRAVITY_SOURCES} ${AIR_RESIST_SOURCES} 
# ${SOLMAG_SOURCES} ${MSIS_SOURCES} ${HWM_SOURCES} ) #my_program.exeができる。
# もしここのmy_programを変えるなら、以下のmy_programも同じ名前にする。

# モジュール出力先の設定
#set_target_properties(my_program PROPERTIES Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod")

set_target_properties(my_program PROPERTIES 
    Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
    # 実行ファイルの出力先をバイナリディレクトリ直下に固定
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)


target_include_directories(my_program PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/mod")





# --- 4. データファイルのコピー (重要) ---
# ${CMAKE_CURRENT_SOURCE_DIR}の使い方については一番下の説明を見よ。
# CMakeLists.txtの場所が相対パスの基準である。
# 個別に書く代わりにリストで管理（可読性のため）
set(SPICE_FILES
    de442.bsp
    earth_latest_high_prec.bpc
    gm_de440.tpc
    naif0012.tls
    pck00011.tpc
    kernels.txt
)

foreach(F_NAME ${SPICE_FILES})
    configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/../J2000_SunMoon/data/${F_NAME}
        ${CMAKE_CURRENT_BINARY_DIR}/data/${F_NAME}
        COPYONLY
    )
endforeach()

#EGM2008のデータをbuild、つまりexeと同じフォルダにコピーする。
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/../kidou_earthgravity/EGM2008_to2190_TideFree_n_le_200.txt
    ${CMAKE_CURRENT_BINARY_DIR}/EGM2008_to2190_TideFree_n_le_200.txt 
    COPYONLY
)

#IAUのxp,yp,dut1,LODを計算するデータを.exeと同じ場所にコピー。
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/../sofa/extra_data/finals.all.iau2000.txt
    ${CMAKE_CURRENT_BINARY_DIR}/finals.all.iau2000.txt
    COPYONLY
)


#地球アルベド計算につかう、地球表面のアルベド率のデータをexeの場所にコピー。
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/../hikari_atsuryoku/data_chikyuu_albedo/CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202602.nc
    ${CMAKE_CURRENT_BINARY_DIR}/CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202602.nc
    COPYONLY
)
#CERES_EBAF-TOA_Ed4.2.1_Subset_200003-202602.ncから特定の年月における
#地球グリッド上のデータを抽出する。
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/../hikari_atsuryoku/extract_albedo.py
    ${CMAKE_CURRENT_BINARY_DIR}/extract_albedo.py
    COPYONLY
)



#海洋潮汐に使う分潮のデータをexeの場所にコピー。
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/../Chouseki/data_Oceantide/fes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txt
    ${CMAKE_CURRENT_BINARY_DIR}/fes2014b.v1.Cnm-Snm_Om1+Om2C20_with_S1_wave.POT_format.txt
    COPYONLY
)


#入力ファイルを実行ファイルと同じ階層にコピー。
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/input.inp"
    "${CMAKE_CURRENT_BINARY_DIR}/input.inp"
    COPYONLY
)


# --- 4. データファイルのコピー (重要) ---

# # MSISのデータ
# configure_file(nrlmsis2.1/msis21.parm ${CMAKE_CURRENT_BINARY_DIR}/msis21.parm COPYONLY)

# # HWM14のデータ群 (bin, datファイルをすべて実行ファイルと同じ場所に配置)
# configure_file(HWM14/hwm123114.bin ${CMAKE_CURRENT_BINARY_DIR}/hwm123114.bin COPYONLY)
# configure_file(HWM14/dwm07b104i.dat ${CMAKE_CURRENT_BINARY_DIR}/dwm07b104i.dat COPYONLY)
# configure_file(HWM14/gd2qd.dat     ${CMAKE_CURRENT_BINARY_DIR}/gd2qd.dat     COPYONLY)

# #SOLMAG用のcsvデータ、処理用のパイソンスクリプトのコピー。
# configure_file(SolarWind_GeoMag/SW-All.csv     ${CMAKE_CURRENT_BINARY_DIR}/SW-All.csv     COPYONLY)
# configure_file(SolarWind_GeoMag/extract_sw.py     ${CMAKE_CURRENT_BINARY_DIR}/extract_sw.py     COPYONLY)


# 1. コピーしたいファイルを一括で定義（パスを含めて記述）
set(DATA_RESOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/nrlmsis2.1/msis21.parm"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/HWM14/hwm123114.bin"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/HWM14/dwm07b104i.dat"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/HWM14/gd2qd.dat"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/SolarWind_GeoMag/SW-All.csv"
    "${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/SolarWind_GeoMag/extract_sw.py"
)

# 2. ループで一気にコピー処理
foreach(SRC_PATH ${DATA_RESOURCES})
    # ファイル名だけを抽出 (例: nrlmsis2.1/msis21.parm -> msis21.parm)
    get_filename_component(FILE_NAME ${SRC_PATH} NAME)
    
    # 実行ファイルと同じ階層にコピー
    configure_file(${SRC_PATH} ${CMAKE_CURRENT_BINARY_DIR}/${FILE_NAME} COPYONLY)
endforeach()


#DTM_2020_F107_Kp.datのデータをbuild、つまりexeと同じフォルダにコピーする。
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/../Effect_Air/mcm-main/data/DTM_2020_F107_Kp.dat
    ${CMAKE_CURRENT_BINARY_DIR}/DTM_2020_F107_Kp.dat
    COPYONLY
)





#MKLを使うときは以下も実行する。
if(USE_MKL)
# MKLのルートを取得。ENV{MKLROOT} は、Intel oneAPI Math Kernel Library（MKL）のインストール場所を示す環境変数。
if(DEFINED ENV{MKLROOT}) #CMakeの中でMKLROOTという環境変数が定義されていれば真。
    set(MKLROOT "$ENV{MKLROOT}")
else() #()はなくてもいい。
    message(FATAL_ERROR "MKLROOT is not defined. Did you run setvars.bat?") # FATAL_ERRORはCMakeを停止させるコマンド。よってMKLROOTが見つからなければビルドは中断される。
endif() #()はなくてもいい。
target_compile_definitions(my_program PRIVATE MKL_ILP64)  # ILP64構成（必要に応じてLP64に変更OK）
#blas95,lapack95の変数の定義を記した.modの場所。
target_include_directories(my_program PRIVATE "${MKLROOT}/include/mkl/intel64/ilp64")
# 静的リンク用のMKLライブラリ（順番が重要！）
target_link_libraries(my_program PRIVATE 
"${MKLROOT}/lib/mkl_blas95_ilp64.lib"  "${MKLROOT}/lib/mkl_lapack95_ilp64.lib" 
"${MKLROOT}/lib/mkl_intel_ilp64.lib" "${MKLROOT}/lib/mkl_sequential.lib" 
"${MKLROOT}/lib/mkl_core.lib" )
endif()#これはif(USE_MKL)の分。

#mklと関係ないlibのリンクはifの外で行う。target_link_librariesは何回書いてもいい。
#追加形式。自作のlibなどもここに書く。CMakeLists.txtの場所からの相対パスでいい。
#${CMAKE_CURRENT_SOURCE_DIR}（この CMakeLists.txt がある場所の絶対パスを自動取得する変数）を
#使って、例えば
# このファイルと同じ場所にある my_lib.lib を指定
#"${CMAKE_CURRENT_SOURCE_DIR}/my_lib.lib"としたり、
# ひとつ上の階層の lib フォルダにある場合
#"${CMAKE_CURRENT_SOURCE_DIR}/../lib/external_calculation.lib"とする。
#${CMAKE_CURRENT_SOURCE_DIR}がなくても相対パスの基準はCMakeLists.txtの場所なので
#多分通るんだけど、確実性のために付けておく。
target_link_libraries(my_program PRIVATE 
sofa_legacy
kernel32.lib user32.lib  gdi32.lib 
 winspool.lib  shell32.lib  ole32.lib oleaut32.lib  
 uuid.lib  comdlg32.lib  advapi32.lib
 ${CMAKE_CURRENT_SOURCE_DIR}/../J2000_SunMoon/toolkit/lib/spicelib.lib
 )

#ターミナルでのコマンド備忘録。ビルド確認したもの。
#CMakeLists.txtを作った後、buildに移動してから次を実行。
#cmake -G "NMake Makefiles" -DCMAKE_Fortran_COMPILER=ifx -DCMAKE_BUILD_TYPE=Debug ..
#cmake --build .
#コンパイルしたらpython ..\plot_results.py --show