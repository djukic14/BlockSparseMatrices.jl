"""
    struct VariableBlockCompressedRowStorage{T,M,P,S} <: AbstractBlockMatrix{T}

A compressed row storage format for block sparse matrices with variable-sized blocks.
This format stores blocks in row-major order, enabling efficient matrix-vector products
and parallel computation.

# Type Parameters

  - `T`: The element type of the matrix.
  - `M`: The type of the matrix blocks.
  - `P`: The integer type used for indexing.
  - `S`: The type of the scheduler.

# Fields

  - `blocks`: A vector of matrix blocks stored in row-major order.
  - `rowptr`: A vector of pointers indicating the start of each block row in the `blocks` vector.
    Similar to CSR format, `rowptr[i]` points to the first block of the i-th block row.
  - `colindices`: A vector where each element is the starting column index of the corresponding block.
    The indices for each block must be contiguous (e.g., if a block starts at column 5 and has 3 columns,
    it occupies columns 5, 6, and 7).
  - `rowindices`: A vector where each element is the starting row index of the corresponding block.
    The indices for each block must be contiguous (e.g., if a block starts at row 10 and has 4 rows,
    it occupies rows 10, 11, 12, and 13).
  - `size`: A tuple representing the total size of the matrix.
  - `scheduler`: A scheduler that manages the parallel computation of matrix-vector products.

# Notes

  - Blocks are sorted by row index first, then by column index within each row.
  - The compressed row storage format allows efficient parallel computation across block rows.
  - This format is particularly efficient for matrix-vector products and can handle variable-sized blocks.
  - Each block must occupy a contiguous range of row and column indices.
"""
struct VariableBlockCompressedRowStorage{T,M,P<:Integer,S} <: AbstractBlockMatrix{T}
    blocks::Vector{M}
    rowptr::Vector{P}
    colindices::Vector{P}
    rowindices::Vector{P}
    size::Tuple{Int,Int}
    scheduler::S
end

"""
    VariableBlockCompressedRowStorage(
        matrices,
        rowindices,
        colindices,
        matrixsize::Tuple{Int,Int};
        scheduler = SerialScheduler()
    )

Constructs a `VariableBlockCompressedRowStorage` from vectors of matrices and their corresponding
row and column indices. The blocks are automatically sorted by row index first, then by column index,
and stored in compressed row storage format.

# Arguments

  - `matrices`: A vector of matrices representing the blocks.
  - `rowindices`: A vector where each element is the starting row index of the corresponding block.
    Each block must occupy contiguous row indices starting from this value.
  - `colindices`: A vector where each element is the starting column index of the corresponding block.
    Each block must occupy contiguous column indices starting from this value.
  - `matrixsize`: The total size of the matrix as a tuple `(nrows, ncols)`.
  - `scheduler`: A scheduler for parallel computation. Defaults to `SerialScheduler()`.

# Returns

  - A `VariableBlockCompressedRowStorage` instance with compressed row storage format.

# Notes

  - Blocks do not need to be provided in sorted order; they will be sorted internally.
  - The row and column indices for each block must be contiguous.
  - Blocks with the same row index are grouped together in the compressed format.
"""
function VariableBlockCompressedRowStorage(
    matrices, rowindices, colindices, matrixsize; scheduler=SerialScheduler()
)
    length(matrices) == length(rowindices) == length(colindices) || throw(
        ArgumentError(
            "Got $(length(matrices)) blocks, $(length(rowindices)) row indices, and $(length(colindices)) column indices",
        ),
    )
    # Block, element and index types as for a `BlockSparseMatrix`: from the declared
    # container types where they are concrete, otherwise from all stored entries.
    M = eltype(matrices)
    T = if isempty(matrices)
        E = M === Union{} ? Any : eltype(M)
        isconcretetype(E) || throw(
            ArgumentError(
                "Pass the blocks as a typed collection, e.g. Matrix{Float64}[], for an empty matrix",
            ),
        )
        E
    else
        _blockeltype(matrices)
    end
    V = promote_type(_startsindextype(rowindices), _startsindextype(colindices))
    V === Union{} && (V = Int)  # no index values at all
    return _vbcrs(T, M, V, matrices, rowindices, colindices, matrixsize, scheduler)
end

# Concrete integer type of the block start indices `starts`: the container's element type
# if it is a concrete integer type, otherwise the promotion of the stored values' types,
# as `_setsindextype` does for index sets. `Union{}` if there are no values.
function _startsindextype(starts)
    S = eltype(starts)
    _isconcreteinteger(S) && return S
    return mapreduce(_valueindextype, promote_type, starts; init=Union{})
end

# Builds a VBCRS with element type `T`, block type `M`, and index type `V`.
function _vbcrs(
    ::Type{T}, ::Type{M}, ::Type{V}, matrices, rowindices, colindices, matrixsize, scheduler
) where {T,M,V}
    if length(matrices) == 0
        return VariableBlockCompressedRowStorage{T,M,V,typeof(scheduler)}(
            M[], V[1], V[], V[], matrixsize, scheduler
        )
    end

    perm = sortperm(1:length(matrices); by=i -> (rowindices[i], colindices[i]))

    # Count unique block rows and build rowptr in one pass
    nblockrows = 0
    prevrow = typemin(V)
    for i in perm
        if rowindices[i] != prevrow
            nblockrows += 1
            prevrow = rowindices[i]
        end
    end

    # Pre-allocate output arrays
    rowptr = Vector{Int}(undef, nblockrows + 1)
    blocks = Vector{M}(undef, length(matrices))
    cindices = Vector{V}(undef, length(matrices))
    rowindicesvec = Vector{V}(undef, nblockrows)

    # Fill the arrays in sorted order
    rowptr[1] = 1
    rowindicesvec[1] = rowindices[perm[1]]
    rowidx = 1

    for (outidx, inidx) in enumerate(perm)
        if rowindices[inidx] != rowindicesvec[rowidx]
            rowidx += 1
            rowptr[rowidx] = outidx
            rowindicesvec[rowidx] = rowindices[inidx]
        end

        blocks[outidx] = matrices[inidx]
        cindices[outidx] = colindices[inidx]
    end
    rowptr[end] = length(matrices) + 1

    return VariableBlockCompressedRowStorage{T,M,V,typeof(scheduler)}(
        blocks, rowptr, cindices, rowindicesvec, matrixsize, scheduler
    )
end

#TODO: add a second ordering for transpose/adjoint MVP?
#TODO: add symmetric version of this

"""
    VariableBlockCompressedRowStorage(
        bsm::BlockSparseMatrix;
        scheduler=bsm.scheduler
    )

Converts a `BlockSparseMatrix` to `VariableBlockCompressedRowStorage` format.

# Arguments

  - `bsm`: A `BlockSparseMatrix` to convert.
  - `scheduler`: A scheduler for parallel computation. Defaults to the scheduler from `bsm`.

# Returns

  - A `VariableBlockCompressedRowStorage` instance in compressed row storage format.

# Notes

  - The index sets of every non-empty block must be contiguous, ascending ranges; otherwise
    an `ArgumentError` is thrown. Blocks with an empty index set are skipped, and an empty
    matrix converts to an empty `VariableBlockCompressedRowStorage`.
  - The conversion uses lazy functors to avoid unnecessary memory allocations during construction.
"""
function VariableBlockCompressedRowStorage(
    bsm::BlockSparseMatrix{T,M,P}; scheduler=bsm.scheduler
) where {T,M,P}
    ids = Int[
        k for
        k in eachindex(bsm.blocks) if _isvbcrsblock(rowindices(bsm, k), colindices(bsm, k))
    ]
    return _vbcrs(
        T,
        M,
        P,
        _Subset(_MatrixFunctor(bsm), ids),
        _Subset(_RowIndexFunctor(bsm), ids),
        _Subset(_ColIndexFunctor(bsm), ids),
        size(bsm),
        scheduler,
    )
end

"""
    VariableBlockCompressedRowStorage(
        sbm::SymmetricBlockMatrix;
        scheduler=sbm.scheduler
    )

Converts a `SymmetricBlockMatrix` to `VariableBlockCompressedRowStorage` format.
The symmetric structure is expanded by including both the diagonal blocks, off-diagonal blocks,
and their transposes explicitly.

# Arguments

  - `sbm`: A `SymmetricBlockMatrix` to convert.
  - `scheduler`: A scheduler for parallel computation. Defaults to the scheduler from `sbm`.

# Returns

  - A `VariableBlockCompressedRowStorage` instance in compressed row storage format.

# Notes

  - The index sets of every non-empty block must be contiguous, ascending ranges; otherwise
    an `ArgumentError` is thrown. Blocks with an empty index set are skipped, and an empty
    matrix converts to an empty `VariableBlockCompressedRowStorage`.
  - The conversion expands the symmetric structure: diagonal blocks are included once, while
    off-diagonal blocks are included twice (once as-is and once transposed).
  - The conversion uses lazy functors to avoid unnecessary memory allocations during construction.
"""
function VariableBlockCompressedRowStorage(
    sbm::SymmetricBlockMatrix{T,D,P,M}; scheduler=sbm.scheduler
) where {T,D,P,M}
    # Block ids as numbered by the symmetric functors: diagonal blocks, then off-diagonal
    # blocks, then their transposes.
    ndiag, noffdiag = length(sbm.diagonals), length(sbm.offdiagonals)
    ids = Int[k for k in 1:ndiag if _isvbcrsblock(sbm.diagonalindices[k])]
    offdiagids = Int[
        k for k in 1:noffdiag if _isvbcrsblock(sbm.rowindices[k], sbm.colindices[k])
    ]
    append!(ids, ndiag .+ offdiagids, ndiag + noffdiag .+ offdiagids)
    # An empty block collection does not affect the block type.
    B = if noffdiag == 0 && ndiag > 0
        D
    elseif ndiag == 0 && noffdiag > 0
        _vbcrsblocktype(M, M)
    else
        _vbcrsblocktype(D, M)
    end
    return _vbcrs(
        T,
        B,
        P,
        _Subset(_SymmetricMatrixFunctor(sbm), ids),
        _Subset(_SymmetricRowIndexFunctor(sbm), ids),
        _Subset(_SymmetricColIndexFunctor(sbm), ids),
        size(sbm),
        scheduler,
    )
end

# A block type for diagonal blocks of type `D`, off-diagonal blocks of type `M`, and the
# transposes of the latter. If `D` and `M` are both dense, or the same sparse type, all
# blocks are converted to their promoted type. Otherwise, e.g. for low-rank blocks or sparse
# blocks with different element types, the blocks are stored as they are and the block type
# is a common supertype.
function _vbcrsblocktype(D, M)
    B = promote_type(D, M)
    isconcretetype(B) && B <: Union{Matrix,SparseMatrixCSC} && return B
    return typejoin(D, M, Base.promote_op(transpose, M))
end

# Whether a block enters the VBCRS format. Blocks with an empty index set contribute
# nothing and are skipped. VBCRS stores only the first row and column of each block, so
# the index sets of all other blocks must be contiguous, ascending ranges.
function _isvbcrsblock(indexsets...)
    any(isempty, indexsets) && return false
    all(i -> i == first(i):last(i), indexsets) ||
        throw(ArgumentError("VBCRS conversion requires contiguous, ascending index sets"))
    return true
end

# The entries `ids` of a lazy block functor, renumbered from 1.
struct _Subset{F}
    f::F
    ids::Vector{Int}
end

Base.getindex(s::_Subset, i::Int) = s.f[s.ids[i]]
Base.length(s::_Subset) = length(s.ids)

for (FunctorName, accessor) in [
    (:_MatrixFunctor, :(f.b.blocks[i])),
    (:_RowIndexFunctor, :(first(rowindices(f.b, i)))),
    (:_ColIndexFunctor, :(first(colindices(f.b, i)))),
]
    @eval begin
        struct $FunctorName{B}
            b::B
        end

        function Base.getindex(f::$FunctorName, i::Int)
            return $accessor
        end
    end
end

# Functors for SymmetricBlockMatrix using metaprogramming
for (FunctorName, diag_accessor, offdiag_accessor, transpose_offdiag_accessor) in [
    (
        :_SymmetricMatrixFunctor,
        :(f.b.diagonals[i]),
        :(f.b.offdiagonals[i - ndiag]),
        :(transpose(f.b.offdiagonals[i - ndiag - noffdiag])),
    ),
    (
        :_SymmetricRowIndexFunctor,
        :(first(f.b.diagonalindices[i])),
        :(first(f.b.rowindices[i - ndiag])),
        :(first(f.b.colindices[i - ndiag - noffdiag])),
    ),
    (
        :_SymmetricColIndexFunctor,
        :(first(f.b.diagonalindices[i])),
        :(first(f.b.colindices[i - ndiag])),
        :(first(f.b.rowindices[i - ndiag - noffdiag])),
    ),
]
    @eval begin
        struct $FunctorName{B}
            b::B
        end

        function Base.getindex(f::$FunctorName, i::Int)
            ndiag = length(f.b.diagonals)
            noffdiag = length(f.b.offdiagonals)

            if i <= ndiag
                return $diag_accessor
            elseif i <= ndiag + noffdiag
                return $offdiag_accessor
            else
                return $transpose_offdiag_accessor
            end
        end
    end
end

function LinearMaps._unsafe_mul!(
    y::AbstractVector,
    A::VariableBlockCompressedRowStorage,
    x::AbstractVector,
    α::Number,
    β::Number,
)
    if iszero(β)
        fill!(y, zero(eltype(y)))
    elseif !isone(β)
        y .*= β
    end
    iszero(α) && return y

    @tasks for browidx in 1:(length(A.rowptr) - 1)
        @set scheduler = BlockSparseMatrices.scheduler(A)
        for bidx in A.rowptr[browidx]:(A.rowptr[browidx + 1] - 1)
            block = A.blocks[bidx]
            x_block = view(x, A.colindices[bidx]:(A.colindices[bidx] + size(block, 2) - 1))
            y_block = view(
                y, A.rowindices[browidx]:(A.rowindices[browidx] + size(block, 1) - 1)
            )
            LinearAlgebra.mul!(y_block, block, x_block, α, true)
        end
    end

    return y
end

function SparseArrays.nnz(A::VariableBlockCompressedRowStorage)
    total = 0
    for block in A.blocks
        total += length(block)
    end
    return total
end

# Dispatch on map type to get the appropriate operation
_block_op(::Type{<:LinearMaps.AdjointMap}) = adjoint
_block_op(::Type{<:LinearMaps.TransposeMap}) = transpose

# Helper function for adjoint/transpose multiplication
function _unsafe_mul_transpose!(
    y::AbstractVector, A::M, x::AbstractVector, α::Number, β::Number
) where {
    M<:Union{
        LinearMaps.AdjointMap{<:Any,<:VariableBlockCompressedRowStorage},
        LinearMaps.TransposeMap{<:Any,<:VariableBlockCompressedRowStorage},
    },
}
    op = _block_op(M)
    lmap = A.lmap
    if iszero(β)
        fill!(y, zero(eltype(y)))
    elseif !isone(β)
        y .*= β
    end
    iszero(α) && return y

    for browidx in 1:(length(lmap.rowptr) - 1)
        for bidx in lmap.rowptr[browidx]:(lmap.rowptr[browidx + 1] - 1)
            block = lmap.blocks[bidx]
            y_block = view(
                y, lmap.colindices[bidx]:(lmap.colindices[bidx] + size(block, 2) - 1)
            )
            x_block = view(
                x, lmap.rowindices[browidx]:(lmap.rowindices[browidx] + size(block, 1) - 1)
            )
            LinearAlgebra.mul!(y_block, op(block), x_block, α, true)
        end
    end

    return y
end

function LinearMaps._unsafe_mul!(
    y::AbstractVector,
    A::Union{
        LinearMaps.AdjointMap{<:Any,<:VariableBlockCompressedRowStorage},
        LinearMaps.TransposeMap{<:Any,<:VariableBlockCompressedRowStorage},
    },
    x::AbstractVector,
)
    fill!(y, zero(eltype(y)))
    return LinearMaps._unsafe_mul!(y, A, x, true, true)
end

function LinearMaps._unsafe_mul!(
    y::AbstractVector,
    A::Union{
        LinearMaps.AdjointMap{<:Any,<:VariableBlockCompressedRowStorage},
        LinearMaps.TransposeMap{<:Any,<:VariableBlockCompressedRowStorage},
    },
    x::AbstractVector,
    α::Number,
    β::Number,
)
    return _unsafe_mul_transpose!(y, A, x, α, β)
end
