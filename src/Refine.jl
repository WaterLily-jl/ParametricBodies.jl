"""
    refine(curve,lims,closed)::Function

Returns a `function(u₀,x,t)` which finds `u⁺ = argmin(d²(u)=|curve(u,t)-x|²)` by solving

    d²′ = (curve(u⁺,t)-x)'*tangent(curve,u⁺,t) = 0

starting from an initial guess `u₀`. The function attempts to Newton step to the root, falling back on
gradient descent if `d²′′<0`. The resulting minimizer respects `u⁺ ∈ lims` and `closed` curves.

    Note: A good inital guess `u₀` is critical for robustly finding the _global_ minimizer.

    Optional inputs:
    - `itmx=10`: Maximum number of steps to take
    - `stpmx=(lims[2]-lims[1])/20`: Maximum step size
    - `stpmn=stpmx/100`: Minimum step size before the loop will exit
    - `stpmd=stpmx/10`: Step size below which `d² ≥ fastd²` will exit the loop
"""
function refine(curve,lims,closed)::Function
    return @inline function(u::T,x,t;fastd²=Inf,itmx=10,stpmx=(lims[2]-lims[1])/20,stpmn=stpmx/100,stpmd=stpmx/10) where T
        d² = sum(abs2, curve(u,t)-x)
        for _ in 1:itmx
            u₀,a,da = u,d²′(curve,u,x,t),d²″(curve,u,x,t)
            step = da < eps(T) ? -copysign(stpmx,a) : -clamp(a/da,-stpmx,stpmx)
            u_new = closed ? mymod(u+step,lims...) : clamp(u+step,lims...)
            d²_new = sum(abs2, curve(u_new,t)-x)
            d²_new > d² && break # overshot
            u, d² = u_new, d²_new
            Δ = min(abs(step),abs(u-u₀))
            (Δ<stpmn || isfinite(fastd²) && Δ<stpmd && d²≥fastd²) && break
        end; u
    end
end
# top-level, so the closure above holds `curve` once
@inline d²′(curve,u,x,t) = (curve(u,t)-x)'*tangent(curve,u,t)
@inline d²″(curve,u,x,t) = derivative(u->d²′(curve,u,x,t),u)
@inline mymod(x,low,high) = low+mod(x-low,high-low)
