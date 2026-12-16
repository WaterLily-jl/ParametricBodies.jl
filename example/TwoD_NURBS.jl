using WaterLily
using ParametricBodies
using StaticArrays
using Plots
# using CUDA
# parameters
function dynamicSpline(;L=2^4,Re=250,U =1,ϵ=0.5,mem=Array)
    # define a flat plat at and angle of attack
    cps = SA[-1   0   1
             0.5 0.25 0]*L .+ SA[2L,3L]

    # needed if control points are moved
    weights,knots = SA[1.,1.,1.],SA[0,0,0,1,1,1.]

    # a non-boundary curve of thinckness √2/2+1
    body = DynamicNurbsBody(NurbsCurve(cps,knots,weights);thk=√2/2+1,boundary=false)

    # make sim
    Simulation((8L,6L),(U,0),L;U,ν=U*L/Re,body,T=Float64,mem)
end

# intialize
sim = dynamicSpline()#mem=CuArray);
t₀,duration,tstep = sim_time(sim),10,0.1;

# run
@gif for tᵢ in range(t₀,t₀+duration;step=tstep)

    # update until time tᵢ in the background
    t = sim.clock.t
    while t < tᵢ*sim.L/sim.U
        # random update
        new_pnts = (SA[-1     0   1
                        0.5 0.25+0.5*sin(π/4*t/sim.L) 0] .+ SA[2,3])*sim.L
        sim.body = update!(sim.body,new_pnts,sim.clock.Δt)
        measure!(sim,t)
        sim_step!(sim;remeasure=false) # evolve Flow
        t = sim.clock.t
    end

    # flood plot
    @inside sim.flow.σ[I] = WaterLily.curl(3,I,sim.flow.u) * sim.L / sim.U
    contourf(clamp.(sim.flow.σ,-10,10)',dpi=300,
             color=palette(:RdBu_11), clims=(-10,10), linewidth=0,
             aspect_ratio=:equal, legend=false, border=:none)
    plot!(sim.body.curve;shift=(0.5,0.5),add_cp=true)

    # print time step
    println("tU/L=",round(tᵢ,digits=4),", Δt=",round(sim.clock.Δt,digits=3))
end