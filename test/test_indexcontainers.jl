using Test
using BlockSparseMatrices
using LinearAlgebra
using SparseArrays
using OhMyThreads: SerialScheduler, DynamicScheduler

# A stand-in for a tree plan: only node IDs and a shared index pool are retained.
struct PlannedIndices{V,P} <: AbstractVector{V}
    plan::P
    nodes::Vector{Int}
end

function PlannedIndices(plan, nodes)
    V = typeof(view(plan.perm, 1:0))
    return PlannedIndices{V,typeof(plan)}(plan, nodes)
end

Base.size(indices::PlannedIndices) = size(indices.nodes)
Base.IndexStyle(::Type{<:PlannedIndices}) = IndexLinear()
function Base.getindex(indices::PlannedIndices, k::Int)
    return view(indices.plan.perm, indices.plan.ranges[indices.nodes[k]])
end

@testset "Shared index containers" begin
    rowplan = (; perm=[4, 1, 5, 2, 3], ranges=[1:2, 3:5])
    colplan = (; perm=Int32[3, 1, 4, 2], ranges=[1:2, 3:4])
    rows = PlannedIndices(rowplan, [1, 1, 2])
    columns = PlannedIndices(colplan, [1, 2, 1])

    @testset "BlockSparseMatrix" begin
        for scheduler in (SerialScheduler(), DynamicScheduler()),
            cols in (columns, [1:2, 3:4, 1:2])

            blocks = [
                [
                    complex(Float64(10k + i), Float64(j - k)) for
                    i in eachindex(rows[k]), j in eachindex(cols[k])
                ] for k in eachindex(rows)
            ]
            A = BlockSparseMatrix(blocks, rows, cols, (5, 4); scheduler)
            @test A.blocks === blocks
            @test A.rowindices === rows
            @test A.colindices === cols
            @test parent(rowindices(A, 1)) === rowplan.perm
            oldconstructor = BlockSparseMatrix{
                ComplexF64,Matrix{ComplexF64},Int,typeof(scheduler)
            }(
                blocks, rows, cols, size(A), A.colors, A.transposecolors, scheduler
            )
            @test oldconstructor.rowindices === rows

            reference = zeros(ComplexF64, 5, 4)
            for k in eachblockindex(A)
                reference[rows[k], cols[k]] .+= blocks[k]
            end
            for op in (identity, transpose, adjoint)
                B, expected = op(A), op(reference)
                x = [complex(i, -i) for i in 1:size(B, 2)]
                y = zeros(ComplexF64, size(B, 1))
                @test mul!(y, B, x) ≈ expected * x
                fill!(y, complex(NaN))
                @test mul!(y, B, x) ≈ expected * x
                @test all(iszero, mul!(y, B, fill(complex(NaN), length(x)), 0, 0))
                fill!(y, 2 + im)
                @test mul!(y, B, fill(complex(NaN), length(x)), 0, 3) ==
                    fill(6 + 3im, length(y))
                fill!(y, 2 + im)
                @test mul!(y, B, x, 2 - im, 3im) ≈ (2 - im) * expected * x .+ 3im * (2 + im)
                @test Matrix(sparse(B)) ≈ expected
            end
        end
    end

    @testset "SymmetricBlockMatrix" begin
        di = PlannedIndices(rowplan, [1, 2])
        ri = PlannedIndices(rowplan, [1])
        ci = PlannedIndices(rowplan, [2])
        diagonals = [
            fill(complex(Float64(k), 1.0), length(di[k]), length(di[k])) for k in 1:2
        ]
        offdiagonals = [fill(2.0 + 3im, 2, 3)]
        reference = zeros(ComplexF64, 5, 5)
        for k in eachindex(diagonals)
            reference[di[k], di[k]] .= diagonals[k]
        end
        reference[ri[1], ci[1]] .= offdiagonals[1]
        reference[ci[1], ri[1]] .= transpose(offdiagonals[1])

        for scheduler in (SerialScheduler(), DynamicScheduler())
            A = SymmetricBlockMatrix(diagonals, di, offdiagonals, ri, ci, (5, 5); scheduler)
            @test A.diagonalindices === di
            @test A.rowindices === ri
            @test A.colindices === ci
            oldconstructor = SymmetricBlockMatrix{
                ComplexF64,Matrix{ComplexF64},Int,Matrix{ComplexF64},typeof(scheduler)
            }(
                diagonals,
                di,
                offdiagonals,
                ri,
                ci,
                size(A),
                A.diagonalcolors,
                A.offdiagonalcolors,
                A.transposeoffdiagonalcolors,
                scheduler,
            )
            @test oldconstructor.diagonalindices === di
            for op in (identity, transpose, adjoint)
                B, expected = op(A), op(reference)
                x = [complex(i, -i) for i in 1:5]
                @test mul!(zeros(ComplexF64, 5), B, x) ≈ expected * x
                y = fill(complex(NaN), 5)
                @test mul!(y, B, x) ≈ expected * x
                @test all(iszero, mul!(y, B, fill(complex(NaN), 5), 0, 0))
                fill!(y, 2 + im)
                @test mul!(y, B, fill(complex(NaN), 5), 0, 3) == fill(6 + 3im, 5)
                @test Matrix(sparse(B)) ≈ expected
            end
        end
    end

    @testset "Empty plans" begin
        indices = PlannedIndices(rowplan, Int[])
        for scheduler in (SerialScheduler(), DynamicScheduler())
            A = BlockSparseMatrix(Matrix{ComplexF64}[], indices, indices, (5, 5); scheduler)
            @test A.rowindices === indices
            @test mul!(zeros(ComplexF64, 5), A, ones(5)) == zeros(5)
            S = SymmetricBlockMatrix{ComplexF64}(
                Matrix{ComplexF64}[],
                indices,
                Matrix{ComplexF64}[],
                indices,
                indices,
                (5, 5);
                scheduler,
            )
            @test S.diagonalindices === indices
            @test mul!(zeros(ComplexF64, 5), S, ones(5)) == zeros(5)
        end
    end
end
