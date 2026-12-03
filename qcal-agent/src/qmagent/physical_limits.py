"""Accept representation roundoff at a bound, never widen its physical scope."""
import math


def within_limits(value,limits):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or len(limits)!=2:return False
    if not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in [value,*limits]):return False
    low,high=limits
    if low>high:return False
    tolerance=4*max(math.ulp(float(x)) for x in [value,low,high])
    return low-tolerance<=value<=high+tolerance
