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

# A concrete index container that detects any attempt to read an index set.
struct UnreadableIndices <: AbstractVector{Vector{Int}} end
Base.size(::UnreadableIndices) = (2,)
Base.getindex(::UnreadableIndices, ::Int) = error("Index sets must not be read")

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

@testset "Index validation" begin
    # Every rule is checked through both entry points: the convenience constructor and the
    # constructor with explicit type parameters.
    S = typeof(SerialScheduler())
    serialcolors(blocks) = [collect(eachindex(blocks))]
    indextype(A) = typeof(A).parameters[3]
    function typedblocksparse(blocks, rows, cols, size; P=Int, checkbounds=true)
        return BlockSparseMatrix{Float64,Matrix{Float64},P,S}(
            blocks,
            rows,
            cols,
            size,
            serialcolors(blocks),
            serialcolors(blocks),
            SerialScheduler();
            checkbounds,
        )
    end
    function typedsymmetric(d, di, o, ri, ci, size; P=Int, checkbounds=true)
        return SymmetricBlockMatrix{Float64,Matrix{Float64},P,Matrix{Float64},S}(
            d,
            di,
            o,
            ri,
            ci,
            size,
            serialcolors(d),
            serialcolors(o),
            serialcolors(o),
            SerialScheduler();
            checkbounds,
        )
    end
    blocks = [ones(2, 2), ones(2, 2)]
    int32ranges = [Int32(1):Int32(2), Int32(3):Int32(4)]
    diagonals = [ones(2, 2), ones(3, 3)]
    offdiagonals = [ones(2, 3)]

    @testset "Optional bounds checks" begin
        indices = UnreadableIndices()
        for construct in (BlockSparseMatrix, typedblocksparse)
            @test_throws ErrorException construct(blocks, indices, indices, (4, 4))
            A = construct(blocks, indices, indices, (4, 4); checkbounds=false)
            @test A.rowindices === indices && A.colindices === indices
            for (rows, cols) in (([0:1, 3:4], [1:2, 3:4]), ([1:2, 3:4], [1:2, 4:5]))
                @test_throws ArgumentError construct(
                    blocks, rows, cols, (4, 4); checkbounds=true
                )
                @test construct(blocks, rows, cols, (4, 4); checkbounds=false).rowindices ===
                    rows
            end
            @test_throws ArgumentError construct(
                blocks, [1:2], [1:2], (4, 4); checkbounds=false
            )
            @test_throws ArgumentError construct(
                blocks, [[1.0, 2.0], [3.0, 4.0]], [1:2, 3:4], (4, 4); checkbounds=false
            )
        end
        @test BlockSparseMatrix(blocks, indices, indices, 4, 4; checkbounds=false).rowindices ===
            indices
        @test_throws ArgumentError typedblocksparse(
            blocks, [1:2, 200:201], [1:2, 3:4], (300, 300); P=Int8, checkbounds=false
        )

        for construct in
            (SymmetricBlockMatrix, SymmetricBlockMatrix{Float64}, typedsymmetric)
            @test_throws ErrorException construct(
                diagonals, indices, offdiagonals, [1:2], [3:5], (5, 5)
            )
            A = construct(
                diagonals, indices, offdiagonals, [1:2], [3:5], (5, 5); checkbounds=false
            )
            @test A.diagonalindices === indices
            for (di, rows, cols) in (
                ([0:1, 3:5], [1:2], [3:5]),
                ([1:2, 3:5], [0:1], [3:5]),
                ([1:2, 3:5], [1:2], [4:6]),
            )
                @test_throws ArgumentError construct(
                    diagonals, di, offdiagonals, rows, cols, (5, 5); checkbounds=true
                )
                @test construct(
                    diagonals, di, offdiagonals, rows, cols, (5, 5); checkbounds=false
                ).diagonalindices === di
            end
            @test_throws ArgumentError construct(
                diagonals, [1:2], offdiagonals, [1:2], [3:5], (5, 5); checkbounds=false
            )
            @test_throws ArgumentError construct(
                diagonals, [1:2, 3:5], offdiagonals, [1:2], [3:5], (5, 6); checkbounds=false
            )
            @test_throws ArgumentError construct(
                diagonals,
                [[1.0, 2.0], [3.0, 4.0, 5.0]],
                offdiagonals,
                [1:2],
                [3:5],
                (5, 5);
                checkbounds=false,
            )
        end
        for construct in (SymmetricBlockMatrix, SymmetricBlockMatrix{Float64})
            @test construct(
                diagonals, indices, offdiagonals, [1:2], [3:5], 5, 5; checkbounds=false
            ).diagonalindices === indices
        end

        plan = (; perm=[4, 1, 5, 2, 3], ranges=[1:2, 3:5])
        rows = PlannedIndices(plan, [1, 2])
        A = BlockSparseMatrix(diagonals, rows, rows, (5, 5); checkbounds=false)
        @test A.rowindices === rows && A.blocks === diagonals
        @test A * ones(5) == [2.0, 3.0, 3.0, 2.0, 3.0]
    end

    @testset "Index sets must contain integers" begin
        for construct in (BlockSparseMatrix, typedblocksparse)
            @test_throws ArgumentError construct(
                blocks, [[1.0, 2.0], [3.0, 4.0]], [1:2, 3:4], (4, 4)
            )
            @test_throws ArgumentError construct(
                blocks, [[true, true], [true, true]], [1:2, 3:4], (4, 4)
            )
        end
        for construct in (SymmetricBlockMatrix, typedsymmetric)
            @test_throws ArgumentError construct(
                diagonals, [[1.0, 2.0], [3.0, 4.0, 5.0]], offdiagonals, [1:2], [3:5], (5, 5)
            )
        end
    end

    @testset "P is the promoted integer type of all index containers" begin
        A = BlockSparseMatrix(blocks, [1:2, 3:4], int32ranges, (4, 4))
        @test indextype(A) == Int
        B = BlockSparseMatrix(blocks, int32ranges, int32ranges, (4, 4))
        @test indextype(B) == Int32
        E = SymmetricBlockMatrix(
            diagonals,
            [Int32(1):Int32(2), Int32(3):Int32(5)],
            offdiagonals,
            [1:2],
            [3:5],
            (5, 5),
        )
        @test indextype(E) == Int
    end

    @testset "Typed constructors convert index sets that do not fit P" begin
        rows, cols = [1:2, 3:4], [1:2, 3:4]
        # Int index sets do not fit into Int32: converted.
        A = typedblocksparse(blocks, rows, cols, (4, 4); P=Int32)
        @test indextype(A) == Int32
        @test eltype(eltype(A.rowindices)) == eltype(eltype(A.colindices)) == Int32
        @test A * ones(4) == fill(2.0, 4)
        # Int32 index sets fit into Int: retained without copying, as are Int index sets.
        B = typedblocksparse(blocks, int32ranges, cols, (4, 4))
        @test B.rowindices === int32ranges
        @test B.colindices === cols
        # Abstractly typed containers are converted.
        C = typedblocksparse(blocks, Any[1:2, 3:4], AbstractVector[1:2, [3, 4]], (4, 4))
        @test C.rowindices isa Vector{Vector{Int}}
        @test C.colindices isa Vector{Vector{Int}}
        @test C * ones(4) == fill(2.0, 4)
        Z = typedsymmetric(
            diagonals, [1:2, 3:5], offdiagonals, [1:2], [3:5], (5, 5); P=Int32
        )
        @test indextype(Z) == Int32
        @test eltype(eltype(Z.diagonalindices)) == Int32
        @test Z * ones(5) ≈
            SymmetricBlockMatrix(
            diagonals, [1:2, 3:5], offdiagonals, [1:2], [3:5], (5, 5)
        ) * ones(5)
        @test_throws ArgumentError typedblocksparse(blocks, rows, cols, (4, 4); P=Bool)
        # Indices that do not fit into P are rejected with an ArgumentError.
        @test_throws ArgumentError typedblocksparse(
            blocks, [1:2, 200:201], [1:2, 3:4], (300, 300); P=Int8
        )
    end

    @testset "Abstract integer element types are converted" begin
        integers = Vector{Integer}[[1, 2], [3, 4]]
        for construct in (BlockSparseMatrix, typedblocksparse)
            A = construct(blocks, integers, [1:2, 3:4], (4, 4))
            @test A.rowindices isa Vector{Vector{Int}}
            @test indextype(A) == Int
            @test A * ones(4) == fill(2.0, 4)
            @test_throws ArgumentError construct(
                blocks, Vector{Integer}[Integer[true, 2], [3, 4]], [1:2, 3:4], (4, 4)
            )
        end
        @test_throws ArgumentError typedblocksparse(
            blocks, [1:2, 3:4], [1:2, 3:4], (4, 4); P=Integer
        )
    end

    @testset "Index containers must hold vectors of indices" begin
        for construct in (BlockSparseMatrix, typedblocksparse)
            @test_throws ArgumentError construct(blocks, 1:4, [1:2, 3:4], (4, 4))
            @test_throws ArgumentError construct(blocks, Any[1, 2], [1:2, 3:4], (4, 4))
        end
    end

    @testset "Mixed index sets are stored concretely" begin
        A = BlockSparseMatrix(blocks, [1:2, [3, 4]], [1:2, 3:4], (4, 4))
        @test isconcretetype(eltype(A.rowindices))
        @test A * ones(4) == fill(2.0, 4)
    end

    @testset "Block and index list counts must match" begin
        for construct in (BlockSparseMatrix, typedblocksparse)
            @test_throws ArgumentError construct(
                blocks, [1:2, 3:4, 1:2], [1:2, 3:4, 1:2], (4, 4)
            )
        end
        for construct in (SymmetricBlockMatrix, typedsymmetric)
            @test_throws ArgumentError construct(
                diagonals, [1:2], offdiagonals, [1:2], [3:5], (5, 5)
            )
            @test_throws ArgumentError construct(
                diagonals, [1:2, 3:5], offdiagonals, [1:2, 1:2], [3:5, 3:5], (5, 5)
            )
        end
    end

    @testset "Indices must lie within the matrix size" begin
        for construct in (BlockSparseMatrix, typedblocksparse)
            @test_throws ArgumentError construct(blocks, [1:2, 3:4], [1:2, 4:5], (4, 4))
            @test_throws ArgumentError construct(blocks, [0:1, 3:4], [1:2, 3:4], (4, 4))
            @test_throws ArgumentError construct(blocks, [1:2, 4:5], [1:2, 3:4], (4, 4))
        end
        for construct in (SymmetricBlockMatrix, typedsymmetric)
            @test_throws ArgumentError construct(
                diagonals, [1:2, 4:6], offdiagonals, [1:2], [3:5], (5, 5)
            )
            @test_throws ArgumentError construct(
                diagonals, [1:2, 3:5], offdiagonals, [1:2], [4:6], (5, 5)
            )
        end
    end

    @testset "A SymmetricBlockMatrix must be square" begin
        for construct in (SymmetricBlockMatrix, typedsymmetric)
            @test_throws ArgumentError construct(
                diagonals, [1:2, 3:5], offdiagonals, [1:2], [3:5], (5, 6)
            )
        end
    end

    @testset "Empty index sets with a parallel scheduler" begin
        A = BlockSparseMatrix(
            [zeros(0, 2), ones(2, 2)],
            [Int[], [3, 4]],
            [[1, 2], [3, 4]],
            (4, 4);
            scheduler=DynamicScheduler(),
        )
        @test A * ones(4) == [0.0, 0.0, 2.0, 2.0]
        B = SymmetricBlockMatrix(
            [zeros(0, 0), ones(2, 2)],
            [Int[], [3, 4]],
            [zeros(0, 2)],
            [Int[]],
            [[1, 2]],
            (4, 4);
            scheduler=DynamicScheduler(),
        )
        @test B * ones(4) == [0.0, 0.0, 2.0, 2.0]
    end

    @testset "VBCRS conversion" begin
        rowplan = (; perm=[4, 1, 5, 2, 3], ranges=[1:2, 3:5])
        rows = PlannedIndices(rowplan, [1, 2])
        A = BlockSparseMatrix([ones(2, 2), ones(3, 2)], rows, [1:2, 3:4], (5, 4))
        @test_throws ArgumentError VariableBlockCompressedRowStorage(A)
        B = SymmetricBlockMatrix(diagonals, rows, offdiagonals, [1:2], [3:5], (5, 5))
        @test_throws ArgumentError VariableBlockCompressedRowStorage(B)

        # Empty matrices convert to empty VBCRS.
        E = BlockSparseMatrix(Matrix{Float64}[], Vector{Int}[], Vector{Int}[], (5, 5))
        V = VariableBlockCompressedRowStorage(E)
        @test size(V) == (5, 5)
        @test V * ones(5) == zeros(5)
        F = SymmetricBlockMatrix(
            Matrix{Float64}[],
            Vector{Int}[],
            Matrix{Float64}[],
            Vector{Int}[],
            Vector{Int}[],
            (5, 5),
        )
        @test VariableBlockCompressedRowStorage(F) * ones(5) == zeros(5)

        # Blocks with an empty index set are skipped.
        C = BlockSparseMatrix(
            [zeros(0, 2), ones(2, 2)], [Int[], [3, 4]], [[1, 2], [3, 4]], (4, 4)
        )
        @test VariableBlockCompressedRowStorage(C) * ones(4) ≈ C * ones(4)
        D = SymmetricBlockMatrix(
            [zeros(0, 0), fill(2.0, 2, 2)],
            [Int[], [3, 4]],
            [zeros(0, 2), ones(2, 2)],
            [Int[], 1:2],
            [[1, 2], 3:4],
            (4, 4),
        )
        x = collect(1.0:4.0)
        @test VariableBlockCompressedRowStorage(D) * x ≈ D * x
        @test D * x ≈ Matrix(sparse(D)) * x

        # The VBCRS block type is the promotion of the diagonal and off-diagonal block types,
        # even when blocks are skipped, and whether or not any blocks remain.
        sym(offrows) = SymmetricBlockMatrix(
            [zeros(0, 0)],
            [Int[]],
            [ones(Float32, length(offrows), 2)],
            [offrows],
            [3:4],
            (4, 4),
        )
        K, L = sym(1:2), sym(1:0)
        VK, VL = VariableBlockCompressedRowStorage(K), VariableBlockCompressedRowStorage(L)
        @test typeof(VK) == typeof(VL)
        @test eltype(VK.blocks) == Matrix{Float64}
        @test VK * x ≈ K * x

        # The VBCRS element type is that of the matrix, whether or not blocks remain.
        csym(offrows) = SymmetricBlockMatrix{ComplexF64}(
            [ones(2, 2)], [1:2], [ones(length(offrows), 2)], [offrows], [3:4], (4, 4)
        )
        cempty = SymmetricBlockMatrix{ComplexF64}(
            [zeros(0, 0)], [Int[]], [zeros(0, 2)], [Int[]], [3:4], (4, 4)
        )
        @test typeof(VariableBlockCompressedRowStorage(csym(1:2))) ==
            typeof(VariableBlockCompressedRowStorage(cempty))

        # With an abstract block type, the VBCRS block type is the same whether or not
        # blocks remain.
        abstractblocks = AbstractMatrix{Float64}[ones(2, 2)]
        Q1 = BlockSparseMatrix(abstractblocks, [1:2], [1:2], (2, 2))
        Q0 = BlockSparseMatrix(AbstractMatrix{Float64}[zeros(0, 2)], [1:0], [1:2], (2, 2))
        @test typeof(VariableBlockCompressedRowStorage(Q1)) ==
            typeof(VariableBlockCompressedRowStorage(Q0))
        @test VariableBlockCompressedRowStorage(Q1) * ones(2) ≈ Q1 * ones(2)

        # The VBCRS index type is P, whether or not blocks remain after skipping.
        int32rows = [Int32(1):Int32(2)]
        G = BlockSparseMatrix([ones(2, 2)], int32rows, [3:4], (4, 4))
        H = BlockSparseMatrix([zeros(0, 2)], [Int32(1):Int32(0)], [3:4], (4, 4))
        @test indextype(G) == indextype(H) == Int
        @test typeof(VariableBlockCompressedRowStorage(G)) ==
            typeof(VariableBlockCompressedRowStorage(H))
        @test VariableBlockCompressedRowStorage(G) * ones(4) ≈ G * ones(4)
    end
end
