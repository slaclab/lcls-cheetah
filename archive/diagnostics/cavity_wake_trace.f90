module cavity_wake_trace

use iso_c_binding, only: c_int
use bmad
use wake_mod, only: track1_sr_wake, track1_lr_wake

implicit none
integer :: reference_unit, particle_unit
logical :: apply_wakes

contains

subroutine install_wake_trace(active) bind(C)
integer(c_int), value :: active
character(4096) path
integer status

call get_environment_variable('BMAD_WAKE_TRACE_PREFIX', path, status=status)
if (status /= 0 .or. len_trim(path) == 0) error stop 'Missing BMAD_WAKE_TRACE_PREFIX'
apply_wakes = (active == 1)
if (active /= 0 .and. active /= 1) error stop 'Invalid wake trace mode'
open(newunit=reference_unit, file=trim(path)//'-reference.csv', status='new', action='write')
open(newunit=particle_unit, file=trim(path)//'-particles.csv', status='new', action='write')
write(reference_unit, '(a)') 'element,owner,owner_p0c,owner_length,amp_scale,scale_with_length,' // &
    's_start,s_end,length,ds_wake,slice_s_start,slice_s_end,rf_s_rel,rf_r_rel,rf_index,rf_p0c'
write(particle_unit, '(a)') 'event,element,particle,p0c,beta,z,pz,charge,px,py,state'
track1_wake_hook_ptr => trace_wake
end subroutine

subroutine close_wake_trace() bind(C)
nullify(track1_wake_hook_ptr)
close(reference_unit)
close(particle_unit)
end subroutine

subroutine trace_wake(bunch, ele, finished)
type(bunch_struct) bunch
type(ele_struct) ele
logical finished
type(ele_struct), pointer :: owner
real(rp) ds_wake, slice_start, slice_end, s_rel, r_rel
integer ix

owner => pointer_to_wake_ele(ele, ds_wake)
if (.not. associated(owner)) error stop 'Wake hook without owner'
if (.not. associated(owner%rf)) error stop 'Wake trace requires RF bookkeeping'
if (owner%rf%ds_step == 0) error stop 'Wake trace requires nonzero RF step length'

! Reproduce create_element_slice's arithmetic without constructing or changing a slice.
slice_start = ele%s - ele%value(l$)
slice_end = slice_start + ds_wake
s_rel = slice_end - owner%s_start
r_rel = (s_rel - 0.5_rp * (owner%value(l$) - owner%value(l_active$))) / owner%rf%ds_step
ix = ele_rf_step_index(-1.0_rp, s_rel, owner)
write(reference_unit, '(*(g0,:,","))') trim(ele%name), trim(owner%name), &
    owner%value(p0c$), owner%value(l$), owner%wake%sr%amp_scale, owner%wake%sr%scale_with_length, &
    ele%s_start, ele%s, ele%value(l$), ds_wake, slice_start, slice_end, s_rel, r_rel, ix, owner%rf%steps(ix)%p0c
call write_particles('before', bunch, ele)

finished = .false.
if (apply_wakes) then
  call track1_sr_wake(bunch, owner)
  call track1_lr_wake(bunch, owner)
  call write_particles('after', bunch, ele)
  finished = .true.
endif
flush(reference_unit)
flush(particle_unit)
end subroutine

subroutine write_particles(event, bunch, ele)
character(*) event
type(bunch_struct) bunch
type(ele_struct) ele
integer i

do i = 1, size(bunch%particle)
  write(particle_unit, '(*(g0,:,","))') event, trim(ele%name), i, bunch%particle(i)%p0c, &
      bunch%particle(i)%beta, bunch%particle(i)%vec(5:6), bunch%particle(i)%charge, &
      bunch%particle(i)%vec(2), bunch%particle(i)%vec(4), bunch%particle(i)%state
enddo
end subroutine

end module
