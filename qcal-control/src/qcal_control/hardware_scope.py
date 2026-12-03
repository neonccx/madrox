"""Pure, explicit LQCS setup selection; callers own leases, backup and reload."""
from copy import deepcopy


def exclude_unused_boards(board_groups, wiring, excluded_boards, snapshots, targets):
    """Return setup values excluding only exact, non-master, unused boards.

    Hardware Manager consumes boardGroups_v1 and wiring_v1 together. Preserve
    the complete configuration for every retained board and shared source.
    This function performs no Registry writes or hardware operations.
    """
    if (not isinstance(excluded_boards,(list,tuple)) or not excluded_boards
            or not all(isinstance(b,str) and b for b in excluded_boards)
            or len(set(excluded_boards))!=len(excluded_boards)):
        raise ValueError('Explicit distinct board exclusions required')
    excluded=set(excluded_boards)
    master,boards=board_groups
    if master in excluded:raise ValueError('Cannot exclude the trigger master')
    if not excluded<={item[0] for item in boards}:
        raise ValueError('Excluded board is absent from the full board catalog')
    if not targets or len(targets)!=len(set(targets)) or set(snapshots)!=set(targets):
        raise ValueError('Exact target snapshot coverage required')
    for target in targets:
        devices=[d for d in snapshots[target]['registry_snapshot'] if d.get('__name__')==target]
        if len(devices)!=1:raise ValueError('Target device identity is ambiguous: '+target)
        for channel in devices[0].get('channels',{}).values():
            if channel and channel[0] in excluded:
                raise ValueError('Excluded board is required by target '+target)
    def excluded_channel(name):
        return any(name==board or name.startswith(board+' ') for board in excluded)
    devices,connections=wiring
    scoped_groups=(master,tuple(item for item in boards if item[0] not in excluded))
    scoped_wiring=(tuple(item for item in devices if not excluded_channel(item[1])),
                  tuple(item for item in connections if not excluded_channel(item[0])))
    return deepcopy(scoped_groups),deepcopy(scoped_wiring)
