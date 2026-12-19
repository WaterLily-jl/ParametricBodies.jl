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
        for _ in 1:itmx
            c,c′,c″ = curve_derivatives(curve,u,t)
            d² = sum(abs2, c-x)
            u₀,d²′,d²″ = u,(c-x)'*c′,c′'*c′+(c-x)'*c″
            step = d²″ < eps(T) ? -copysign(stpmx,d²′) : -clamp(d²′/d²″,-stpmx,stpmx)
            u_new = closed ? mymod(u+step,lims...) : clamp(u+step,lims...)
            d²_new = sum(abs2, curve(u_new,t)-x)
            d²_new > d² && break # overshot
            u = u_new
            Δ = min(abs(step),abs(u-u₀))
            (Δ<stpmn || isfinite(fastd²) && Δ<stpmd && d²_new≥fastd²) && break
        end; u
    end
end
# c, c′ and c″ at `u` from one evaluation of `curve` on a second-order dual
@inline function curve_derivatives(curve,u::T,t) where T
    D = Dual{_InnerTag}
    c = curve(D(D(u,one(T)),D(one(T),zero(T))),t)
    map(cᵢ->_iv(_iv(cᵢ)),c),map(cᵢ->_ip(_iv(cᵢ),1),c),map(cᵢ->_ip(_ip(cᵢ,1),1),c)
end
# value counterpart of WaterLily's `_ip`
@inline _iv(y::Dual{_InnerTag}) = value(y)
@inline _iv(y) = y
@inline mymod(x,low,high) = low+mod(x-low,high-low)
