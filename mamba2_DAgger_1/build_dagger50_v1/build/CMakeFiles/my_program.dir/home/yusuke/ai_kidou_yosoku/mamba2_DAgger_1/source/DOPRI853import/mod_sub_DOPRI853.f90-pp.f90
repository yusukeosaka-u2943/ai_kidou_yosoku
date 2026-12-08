# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/DOPRI853import/mod_sub_DOPRI853.f90"
# 1 "<built-in>"
# 1 "<command-line>"
# 1 "/home/yusuke/ai_kidou_yosoku/mamba2_DAgger_1/source/DOPRI853import/mod_sub_DOPRI853.f90"
!> test3_DOPRI853_kirihanashi.f90をサブルーチン化。
module mod_solve_DOPRI853
    implicit none
    
contains
    
!> 初期時刻initial_TCG(20260316にinitial_ETからTCGに変更した)とGCRF(J2000から20260316に変更した)でのxyz(km),vxvyvz(km/s)。
!> この二つだけを入力にしておく。計算終了時間time_calc_endはあとでグローバルな
!> モジュールteisuuにおくか、inpファイルで指定できるようにする。
!> 20260410第一引数のinitial_TCGは消した。値を使ってなかったので。
subroutine solver_DOPRI853(state_vec_initial)
    use dop853_module, only: dop853_class, wp => dop853_wp
    use global_data_DOPRI853     ! 変数をインポート。6成分int_num_r=6。
    !my_subroutinesは見やすさのために分離した。rhs(=dxdt)が長くなることが予想されるので。
    use def_force_dxdt_GCRF_TCG!全ての力のサブルーチンrhs。
    use def_solout!souloutのサブルーチン。
    !use teisuu_Stars!とりあえずファイル番号number_outtextのため。

    use teisuu_EG, only : number_outtext,utc_start,number_outtext_force,&
    &Kp6,use_gosa_initial,&
    &gosa_pos_cm_dir_R_doukei,gosa_pos_cm_dir_T_alongtrack,gosa_pos_cm_dir_N_AM,&
    &gosa_vel_cms_dir_R_doukei,gosa_vel_cms_dir_T_alongtrack,gosa_vel_cms_dir_N_AM,&
    &a_km_WGS84_ITRFTT


    
    !初期時刻と初期状態ベクトル。
    !real(8), intent(in) :: initial_TCG
    real(8), intent(in) ::  state_vec_initial(1:int_num_rv)

    type(dop853_class) :: solver
    logical :: status_ok
    real(wp) :: rtol(1:int_num_rv), atol(1:int_num_rv)
    integer :: idid, int_ini

    !time_calc_endはとりあえずglobal_data_DOPRI853に移動した。さらに移動するかも。
    !time_calc_end = 10.0_wp!何秒後に計算を終えるか。

    real(8) :: keika_time
    real(8) :: state_vector(1:6)

    !計算を終える時刻。初期ET+keisan_kikan_sec。
    !real(8) :: keisan_owari_jikoku



!intent(in)の変数の値を渡しておく。solver%integrateの1,2引数がintent(inout)なので。
    keika_time=0.0d0!initial_TCG
    state_vector=state_vec_initial

    !これらの値は無次元量じゃないかも。注意。
    rtol = 1.0e-10_wp
    atol = 1.0e-10_wp

    !number_outtextを可変の値にしたので、このファイルを開く操作は
    !サブルーチンにして、プログラムで実行する。
    ! !newunit=にして、安全な番号を自動で割り振る。
    ! open(newunit=number_outtext, file='out_kidou.txt', status='replace')
    write(number_outtext,*) "# UTC_start=", utc_start

    write(number_outtext,*) "# Kp(1)=", Kp6(1)
    write(number_outtext,*) "# Kp(2)=", Kp6(2)
    write(number_outtext,*) "# Kp(3)=", Kp6(3)
    write(number_outtext,*) "# Kp(4)=", Kp6(4)
    write(number_outtext,*) "# Kp(5)=", Kp6(5)
    write(number_outtext,*) "# Kp(6)=", Kp6(6)
    write(number_outtext,*) "# kintenkoudo(km)=", Kp6(1)*(1.0d0-Kp6(2))-a_km_WGS84_ITRFTT
if(use_gosa_initial)then!これがTのときは誤差を含めてrvを計算する。!誤差は入力ファイルから
    write(number_outtext,*) "# gosa_pos_cm_dir_R_doukei=", gosa_pos_cm_dir_R_doukei
    write(number_outtext,*) "# gosa_pos_cm_dir_T_alongtrack=", gosa_pos_cm_dir_T_alongtrack
    write(number_outtext,*) "# gosa_pos_cm_dir_N_AM=", gosa_pos_cm_dir_N_AM
    write(number_outtext,*) "# gosa_vel_cms_dir_R_doukei=", gosa_vel_cms_dir_R_doukei
    write(number_outtext,*) "# gosa_vel_cms_dir_T_alongtrack=", gosa_vel_cms_dir_T_alongtrack
    write(number_outtext,*) "# gosa_vel_cms_dir_N_AM=", gosa_vel_cms_dir_N_AM

end if



write(number_outtext, '(14a25)') &
    '#     Time(sec,TCG)', &
    'pos_GCRF_X', 'pos_GCRF_Y', 'pos_GCRF_Z', 'vel_GCRF_V_X', 'vel_GCRF_V_Y', 'vel_GCRF_V_Z', &
    & 'semi_major_a (km)', 'eccentricity_e', 'inclination_i (rad)', 'RAAN_Omega (rad)', &
    &'arg_per_omega (rad)', 'heikin_anom_M0 (rad)', 'kinten_koudo_km'

    !t_out_nextはglobal_data_DOPRI853で定義され、soloutで使用され、値が更新される。
    !一定時間(変数はｄｔ＿ｏｕｔ、検索回避のため大文字にしている)ごとにデータを書き出すための変数。
    t_out_next = keika_time

    !力の要素ごとの大きさを記録。rhsではステップを何度も繰り返すので、soloutでのみ記録。
    !teisuu_EGのサブルーチンに移動。ファイル名もinpで与えるので。
    !open(number_outtext_force, file='out_kasokudo_kms2.txt', status='replace')
    write(number_outtext_force,*) "# UTC_start=", utc_start
            write(number_outtext_force, '(9a25)') 't_out_next', 'main_jyuuryoku',&
                & 'chikyuu_jyuuryoku','air','Stars','taiyoufukusya','albedo','netsuhousya','ippansoutairon'

    !ここでサブルーチンsoloutが呼び出されている。
    !fcn,solout(等号の左側)はDOP853のキーワード引数。
    !引数の渡し方は、
    !順番で指定(普通の関数の引数のように)。
    !キーワード引数だけで指定(全て、キーワード引数=の形)。
    !混合(最初のいくつかは順番で、キーワード引数が現れたらそれ以降はキーワード引数のみ)。
    !この三つ。
    !rhsはinitializeを通じてsolverに渡され、integrateで使用される。
    !初期時刻はここではなく、次のintegrateで渡される。
    call solver%initialize(int_num_rv, fcn=rhs_GCRF_TCG, solout=solout, &
                           icomp=[(int_ini, int_ini=1, int_num_rv)], &
                           status_ok=status_ok)
!初期化に失敗したら止める。
if (.not. status_ok) then
    write(*,*) 'Error: DOP853 initialization failed.'
    error stop
end if                           
! ! if (.not. status_ok) stopこれで止まれば初期化失敗。 


!solver%integrateの第三引数には、計算を終える絶対時刻を代入する。
!keisan_owari_jikoku=keisan_kikan_sec_TCG
    !call solver%integrate(time, state_vector, time_calc_end, rtol, atol, 2, idid)←これは間違い。
!第一引数が計算開始時間。
call solver%integrate(keika_time, state_vector, keisan_kikan_sec_TCG, rtol, atol, 2, idid)



    close(number_outtext)
    close(number_outtext_force)
    call solver%destroy()

    
if (idid < 0) then
    write(*,*) 'Error: DOP853 integration failed. idid =', idid
    error stop
end if

    write(*,*) "Finished. idid =", idid

end subroutine solver_DOPRI853

end module mod_solve_DOPRI853
