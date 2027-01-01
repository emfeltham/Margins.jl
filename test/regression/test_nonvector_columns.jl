# test/regression/test_nonvector_columns.jl
#
# Regression test: columns that are not a `Vector` / `CategoricalArray`.
#
# A view of a data frame, and the ChainedVector columns CSV.jl returns when it parses with several
# tasks, gave effects of exactly 0 with SE 0 and no warning under backend=:ad (Margins 3.1.0 with
# FormulaCompiler 1.5.0). Every entry point must give the results of the copied data.

using Test
using DataFrames, CategoricalArrays, GLM, Random
using Margins

# A vector type of our own, so that the test does not depend on what CSV.jl returns
struct WrappedVector{T, V<:AbstractVector{T}} <: AbstractVector{T}
    parent::V
end
Base.size(v::WrappedVector) = size(v.parent)
Base.getindex(v::WrappedVector, i::Int) = v.parent[i]

@testset "Columns that are not a Vector" begin
    Random.seed!(11); n = 300
    d = DataFrame(x = randn(n), z = randn(n), k = rand(1:5, n), f = Float32.(randn(n)), b = rand(Bool, n),
                  g = categorical(rand(["a", "b", "c"], n); levels=["c", "a", "b"]), w = rand(n) .+ 0.1)
    d.y = rand(n) .< 1 ./ (1 .+ exp.(-(0.5 .* d.x .+ 0.8 .* d.z .+ 0.3 .* d.b)))
    m = glm(@formula(y ~ x * b + x * z + k + f + g), d, Binomial(), LogitLink())

    num(r) = (t = DataFrame(r); reduce(vcat, [Float64.(t[!, c]) for c in names(t) if c in ("estimate", "se", "second_diff")]))
    same(r1, r2) = isapprox(num(r1), num(r2); rtol=1e-8)

    wrapped = copy(d)
    for c in (:x, :z, :k, :f, :b, :w)
        wrapped[!, c] = WrappedVector(d[!, c])
    end
    bits = copy(d); bits.b = BitVector(d.b)
    sources = ("view" => view(d, 1:n, :), "wrapped" => wrapped, "BitVector" => bits,
               "column table of views" => map(c -> view(c, 1:n), (; (Symbol(k) => d[!, k] for k in names(d))...)))

    calls = (
        "effects, :ad" => s -> population_margins(m, s),
        "effects, :fd" => s -> population_margins(m, s; backend=:fd),
        "link scale" => s -> population_margins(m, s; vars=[:x, :z], scale=:link),
        "elasticity" => s -> population_margins(m, s; vars=[:x, :f], measure=:elasticity),
        "groups, weights" => s -> population_margins(m, s; vars=[:x], groups=:g, weights=:w),
        "quartile groups" => s -> population_margins(m, s; vars=[:x], groups=(:z, 4)),
        "scenarios" => s -> population_margins(m, s; vars=[:x], scenarios=(z=[0.0, 1.0],)),
        "predictions" => s -> population_margins(m, s; type=:predictions),
        "effects at means" => s -> profile_margins(m, s, means_grid(s)),
        "predictions at means" => s -> profile_margins(m, s, means_grid(m, s); type=:predictions),
        "effects at a grid" => s -> profile_margins(m, s, cartesian_grid(x=[0.0, 1.0]); vars=[:z, :g]),
        "second difference, Bool" => s -> second_differences(m, s, :x, :b),
        "second difference, categorical" => s -> second_differences(m, s, :x, :g),
        "second difference, continuous" => s -> second_differences(m, s, :x, :z))

    @testset "$name: $call" for (call, f) in calls, (name, s) in sources
        ref = f(d)
        @test same(f(s), ref)
        call == "effects, :ad" && @test all(!iszero, DataFrame(ref).estimate)
    end

    # A view of some rows is those rows (the categorical pool keeps its unused levels and its order)
    @test same(population_margins(m, view(d, 1:100, :)), population_margins(m, d[1:100, :]))

    # A reference grid with such columns
    grid = DataFrame(x = [0.0, 1.0, 2.0], z = 0.5, k = 2.0, f = 0.0, b = true, g = categorical(["a", "a", "b"]; levels=["c", "a", "b"]))
    gw = copy(grid); gw[!, :x] = WrappedVector(grid.x); gw[!, :g] = view(grid.g, 1:3)
    for type in (:effects, :predictions)
        kw = type === :effects ? (; vars=[:x, :z]) : (;)
        @test same(profile_margins(m, d, gw; type, kw...), profile_margins(m, d, grid; type, kw...))
    end

    # Against a known answer: in a linear model the AME of x is b_x + b_xz * mean(z)
    c = DataFrame(x = WrappedVector(randn(2_000)), z = WrappedVector(randn(2_000)); copycols=false)
    @test c.x isa WrappedVector
    c.y = 1 .+ 2 .* c.x .+ c.x .* c.z
    mc = lm(@formula(y ~ x * z), c)
    @test same(population_margins(mc, c), population_margins(mc, DataFrame(x=collect(c.x), z=collect(c.z))))
    @test DataFrame(population_margins(mc, c; vars=[:x])).estimate[1] ≈ 2 + sum(c.z) / 2_000
end
