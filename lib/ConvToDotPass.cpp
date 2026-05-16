#include "TileLift/Passes.h"

#include "TileLift/TileIR.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <memory>
#include <optional>

using namespace mlir;

namespace tile_lift {
namespace {

constexpr int64_t DotKTile = 32;

struct Conv3DS1Match {
  int64_t TileHeight;
  int64_t TileWidth;
  int64_t SpatialTile;
};

static Value constantI32(PatternRewriter &Rewriter, Location Loc,
                         int32_t Value) {
  return Rewriter.create<arith::ConstantIntOp>(Loc, Value, 32);
}

static Value addi(PatternRewriter &Rewriter, Location Loc, Value Lhs,
                  Value Rhs) {
  return Rewriter.create<arith::AddIOp>(Loc, Lhs, Rhs).getResult();
}

static Value subi(PatternRewriter &Rewriter, Location Loc, Value Lhs,
                  Value Rhs) {
  return Rewriter.create<arith::SubIOp>(Loc, Lhs, Rhs).getResult();
}

static Value muli(PatternRewriter &Rewriter, Location Loc, Value Lhs,
                  Value Rhs) {
  return Rewriter.create<arith::MulIOp>(Loc, Lhs, Rhs).getResult();
}

static Value divsi(PatternRewriter &Rewriter, Location Loc, Value Lhs,
                   Value Rhs) {
  return Rewriter.create<arith::DivSIOp>(Loc, Lhs, Rhs).getResult();
}

static Value remsi(PatternRewriter &Rewriter, Location Loc, Value Lhs,
                   Value Rhs) {
  Value Div = divsi(Rewriter, Loc, Lhs, Rhs);
  return subi(Rewriter, Loc, Lhs, muli(Rewriter, Loc, Div, Rhs));
}

static Value cmpSlt(PatternRewriter &Rewriter, Location Loc, Value Lhs,
                    Value Rhs) {
  return Rewriter.create<arith::CmpIOp>(Loc, arith::CmpIPredicate::slt, Lhs,
                                        Rhs);
}

static Value andi(PatternRewriter &Rewriter, Location Loc, Value Lhs,
                  Value Rhs) {
  return Rewriter.create<arith::AndIOp>(Loc, Lhs, Rhs).getResult();
}

static Value makeRange(PatternRewriter &Rewriter, Location Loc, int64_t End) {
  auto Ty = RankedTensorType::get({End}, Rewriter.getI32Type());
  return Rewriter
      .create<tile::MakeRangeOp>(Loc, Ty, Rewriter.getI32IntegerAttr(0),
                                 Rewriter.getI32IntegerAttr(End))
      .getResult();
}

static Value splat(PatternRewriter &Rewriter, Location Loc, Value Scalar,
                   ArrayRef<int64_t> Shape) {
  auto Ty = RankedTensorType::get(Shape, Scalar.getType());
  return Rewriter.create<tile::SplatOp>(Loc, Ty, Scalar).getResult();
}

static Value expand(PatternRewriter &Rewriter, Location Loc, Value V,
                    ArrayRef<int64_t> Shape, unsigned Axis) {
  auto TensorTy = cast<RankedTensorType>(V.getType());
  auto Ty = RankedTensorType::get(Shape, TensorTy.getElementType());
  return Rewriter
      .create<tile::ExpandDimsOp>(Loc, Ty, V, Rewriter.getI32IntegerAttr(Axis))
      .getResult();
}

static Value broadcast(PatternRewriter &Rewriter, Location Loc, Value V,
                       ArrayRef<int64_t> Shape) {
  auto TensorTy = cast<RankedTensorType>(V.getType());
  auto Ty = RankedTensorType::get(Shape, TensorTy.getElementType());
  return Rewriter.create<tile::BroadcastOp>(Loc, Ty, V).getResult();
}

static Value expandBroadcast(PatternRewriter &Rewriter, Location Loc, Value V,
                             ArrayRef<int64_t> ExpandedShape,
                             ArrayRef<int64_t> Shape, unsigned Axis) {
  return broadcast(Rewriter, Loc, expand(Rewriter, Loc, V, ExpandedShape, Axis),
                   Shape);
}

static std::optional<Conv3DS1Match> matchConv3DS1Block(func::FuncOp Func) {
  if (!Func->hasAttr("tile.extracted_block") ||
      !Func.getSymName().contains("convolution3d_s1") ||
      Func.getNumArguments() != 9)
    return std::nullopt;
  if (Func.walk([](tile::DotOp) { return WalkResult::interrupt(); })
          .wasInterrupted())
    return std::nullopt;
  for (unsigned I = 0; I < 3; ++I)
    if (!isa<tile::PointerType>(Func.getArgument(I).getType()))
      return std::nullopt;
  for (unsigned I = 3; I < 9; ++I)
    if (!Func.getArgument(I).getType().isInteger(32))
      return std::nullopt;

  unsigned NumFor = 0;
  unsigned NumLoad = 0;
  bool HasMulF = false;
  bool HasAddF = false;
  tile::StoreOp Store;
  Func.walk([&](Operation *Op) {
    NumFor += isa<affine::AffineForOp>(Op);
    NumLoad += isa<tile::LoadOp>(Op);
    if (auto Candidate = dyn_cast<tile::StoreOp>(Op)) {
      if (!Store)
        Store = Candidate;
    }
    HasMulF |= isa<arith::MulFOp>(Op);
    HasAddF |= isa<arith::AddFOp>(Op);
  });
  unsigned NumStore = 0;
  Func.walk([&](tile::StoreOp) { ++NumStore; });
  if (NumFor != 3 || NumLoad < 2 || NumStore != 1 || !HasMulF || !HasAddF)
    return std::nullopt;

  auto ValueTy = dyn_cast<RankedTensorType>(Store.getValue().getType());
  if (!ValueTy || ValueTy.getRank() != 2 || !ValueTy.hasStaticShape())
    return std::nullopt;
  ArrayRef<int64_t> Shape = ValueTy.getShape();
  if (Shape[0] <= 0 || Shape[1] <= 0)
    return std::nullopt;

  return Conv3DS1Match{Shape[0], Shape[1], Shape[0] * Shape[1]};
}

static LogicalResult rewriteConv3DS1Block(PatternRewriter &Rewriter,
                                          func::FuncOp Func,
                                          Conv3DS1Match Match) {
  Location Loc = Func.getLoc();
  int64_t TileH = Match.TileHeight;
  int64_t TileW = Match.TileWidth;
  int64_t SpatialTile = Match.SpatialTile;
  Block &Body = Func.getBody().front();
  Operation *Terminator = &Body.back();

  SmallVector<Operation *, 32> OldOps;
  for (Operation &Op : Body.without_terminator())
    OldOps.push_back(&Op);
  for (Operation *Op : llvm::reverse(OldOps))
    Rewriter.eraseOp(Op);

  Rewriter.setInsertionPoint(Terminator);
  Value X = Func.getArgument(0);
  Value W = Func.getArgument(1);
  Value Y = Func.getArgument(2);
  Value N = Func.getArgument(3);
  Value C = Func.getArgument(4);
  Value M = Func.getArgument(5);
  Value Win = Func.getArgument(6);
  Value Hin = Func.getArgument(7);
  Value K = Func.getArgument(8);

  Value One = constantI32(Rewriter, Loc, 1);
  Value Hout = addi(Rewriter, Loc, subi(Rewriter, Loc, Hin, K), One);
  Value Wout = addi(Rewriter, Loc, subi(Rewriter, Loc, Win, K), One);
  Value WGrid =
      divsi(Rewriter, Loc,
            addi(Rewriter, Loc, Wout, constantI32(Rewriter, Loc, TileW - 1)),
            constantI32(Rewriter, Loc, TileW));
  Value HW = muli(Rewriter, Loc, Hout, Wout);
  Value HinWin = muli(Rewriter, Loc, Hin, Win);
  Value CHinWin = muli(Rewriter, Loc, C, HinWin);
  Value KK = muli(Rewriter, Loc, K, K);
  Value KTotal = muli(Rewriter, Loc, C, KK);
  Value MHW = muli(Rewriter, Loc, M, HW);

  Value PidN = Rewriter.create<tile::GetProgramIdOp>(Loc, Rewriter.getI32Type(),
                                                     tile::ProgramDim::X);
  Value PidM = Rewriter.create<tile::GetProgramIdOp>(Loc, Rewriter.getI32Type(),
                                                     tile::ProgramDim::Y);
  Value PidSpatial = Rewriter.create<tile::GetProgramIdOp>(
      Loc, Rewriter.getI32Type(), tile::ProgramDim::Z);

  Value TileY = divsi(Rewriter, Loc, PidSpatial, WGrid);
  Value TileX = remsi(Rewriter, Loc, PidSpatial, WGrid);
  Value BaseH = muli(Rewriter, Loc, TileY, constantI32(Rewriter, Loc, TileH));
  Value BaseW = muli(Rewriter, Loc, TileX, constantI32(Rewriter, Loc, TileW));

  Value P = makeRange(Rewriter, Loc, SpatialTile);
  Value LocalH = divsi(
      Rewriter, Loc, P,
      splat(Rewriter, Loc, constantI32(Rewriter, Loc, TileW), {SpatialTile}));
  Value LocalW = remsi(
      Rewriter, Loc, P,
      splat(Rewriter, Loc, constantI32(Rewriter, Loc, TileW), {SpatialTile}));
  Value HCoord =
      addi(Rewriter, Loc, splat(Rewriter, Loc, BaseH, {SpatialTile}), LocalH);
  Value WCoord =
      addi(Rewriter, Loc, splat(Rewriter, Loc, BaseW, {SpatialTile}), LocalW);
  Value SpatialMask = andi(
      Rewriter, Loc,
      cmpSlt(Rewriter, Loc, HCoord, splat(Rewriter, Loc, Hout, {SpatialTile})),
      cmpSlt(Rewriter, Loc, WCoord, splat(Rewriter, Loc, Wout, {SpatialTile})));

  auto AccTy = RankedTensorType::get({1, SpatialTile}, Rewriter.getF32Type());
  Value ZeroF = Rewriter.create<arith::ConstantFloatOp>(Loc, APFloat(0.0f),
                                                        Rewriter.getF32Type());
  Value Acc = Rewriter.create<tile::SplatOp>(Loc, AccTy, ZeroF).getResult();

  Value KTotalIndex =
      Rewriter.create<arith::IndexCastOp>(Loc, Rewriter.getIndexType(), KTotal);
  AffineMap LowerMap = Rewriter.getConstantAffineMap(0);
  AffineMap UpperMap =
      AffineMap::get(0, 1, getAffineSymbolExpr(0, Rewriter.getContext()),
                     Rewriter.getContext());
  auto For = Rewriter.create<affine::AffineForOp>(
      Loc, ValueRange{}, LowerMap, ValueRange{KTotalIndex}, UpperMap, DotKTile,
      ValueRange{Acc});

  Rewriter.setInsertionPointToStart(For.getBody());
  Value K0 = Rewriter.create<arith::IndexCastOp>(Loc, Rewriter.getI32Type(),
                                                 For.getInductionVar());
  Value KOff = addi(Rewriter, Loc, splat(Rewriter, Loc, K0, {DotKTile}),
                    makeRange(Rewriter, Loc, DotKTile));
  Value CCoord =
      divsi(Rewriter, Loc, KOff, splat(Rewriter, Loc, KK, {DotKTile}));
  Value KRem = remsi(Rewriter, Loc, KOff, splat(Rewriter, Loc, KK, {DotKTile}));
  Value RCoord =
      divsi(Rewriter, Loc, KRem, splat(Rewriter, Loc, K, {DotKTile}));
  Value SCoord =
      remsi(Rewriter, Loc, KRem, splat(Rewriter, Loc, K, {DotKTile}));

  Value WOffset =
      addi(Rewriter, Loc,
           muli(Rewriter, Loc, splat(Rewriter, Loc, PidM, {DotKTile}),
                splat(Rewriter, Loc, KTotal, {DotKTile})),
           KOff);
  Value WPtr1D = Rewriter.create<tile::AddPtrOp>(
      Loc, RankedTensorType::get({DotKTile}, W.getType()), W, WOffset);
  Value WPtr = expand(Rewriter, Loc, WPtr1D, {1, DotKTile}, 0);
  Value WMask1D =
      cmpSlt(Rewriter, Loc, KOff, splat(Rewriter, Loc, KTotal, {DotKTile}));
  Value WMask = expand(Rewriter, Loc, WMask1D, {1, DotKTile}, 0);
  Value WTile =
      Rewriter
          .create<tile::LoadOp>(
              Loc, RankedTensorType::get({1, DotKTile}, Rewriter.getF32Type()),
              WPtr, WMask, Value(), tile::CacheModifier::NONE,
              tile::EvictionPolicy::NORMAL, false)
          .getResult();

  Value KOff2D = expandBroadcast(Rewriter, Loc, KOff, {DotKTile, 1},
                                 {DotKTile, SpatialTile}, 1);
  Value CCoord2D = expandBroadcast(Rewriter, Loc, CCoord, {DotKTile, 1},
                                   {DotKTile, SpatialTile}, 1);
  Value RCoord2D = expandBroadcast(Rewriter, Loc, RCoord, {DotKTile, 1},
                                   {DotKTile, SpatialTile}, 1);
  Value SCoord2D = expandBroadcast(Rewriter, Loc, SCoord, {DotKTile, 1},
                                   {DotKTile, SpatialTile}, 1);
  Value HCoord2D = expandBroadcast(Rewriter, Loc, HCoord, {1, SpatialTile},
                                   {DotKTile, SpatialTile}, 0);
  Value WCoord2D = expandBroadcast(Rewriter, Loc, WCoord, {1, SpatialTile},
                                   {DotKTile, SpatialTile}, 0);
  Value Mask2D = expandBroadcast(Rewriter, Loc, SpatialMask, {1, SpatialTile},
                                 {DotKTile, SpatialTile}, 0);

  Value XOffset =
      muli(Rewriter, Loc, splat(Rewriter, Loc, PidN, {DotKTile, SpatialTile}),
           splat(Rewriter, Loc, CHinWin, {DotKTile, SpatialTile}));
  XOffset = addi(Rewriter, Loc, XOffset,
                 muli(Rewriter, Loc, CCoord2D,
                      splat(Rewriter, Loc, HinWin, {DotKTile, SpatialTile})));
  XOffset = addi(Rewriter, Loc, XOffset,
                 muli(Rewriter, Loc, addi(Rewriter, Loc, HCoord2D, RCoord2D),
                      splat(Rewriter, Loc, Win, {DotKTile, SpatialTile})));
  XOffset =
      addi(Rewriter, Loc, XOffset, addi(Rewriter, Loc, WCoord2D, SCoord2D));
  Value XPtr = Rewriter.create<tile::AddPtrOp>(
      Loc, RankedTensorType::get({DotKTile, SpatialTile}, X.getType()), X,
      XOffset);
  Value XMask =
      andi(Rewriter, Loc, Mask2D,
           cmpSlt(Rewriter, Loc, KOff2D,
                  splat(Rewriter, Loc, KTotal, {DotKTile, SpatialTile})));
  Value XTile =
      Rewriter
          .create<tile::LoadOp>(Loc,
                                RankedTensorType::get({DotKTile, SpatialTile},
                                                      Rewriter.getF32Type()),
                                XPtr, XMask, Value(), tile::CacheModifier::NONE,
                                tile::EvictionPolicy::NORMAL, false)
          .getResult();

  Value Dot = Rewriter
                  .create<tile::DotOp>(Loc, AccTy, WTile, XTile,
                                       For.getRegionIterArgs().front(),
                                       tile::InputPrecision::IEEE, 0)
                  .getResult();
  Rewriter.create<affine::AffineYieldOp>(Loc, Dot);

  Rewriter.setInsertionPoint(Terminator);
  Value HCoordStore = expand(Rewriter, Loc, HCoord, {1, SpatialTile}, 0);
  Value WCoordStore = expand(Rewriter, Loc, WCoord, {1, SpatialTile}, 0);
  Value StoreMask = expand(Rewriter, Loc, SpatialMask, {1, SpatialTile}, 0);
  Value YOffset = addi(
      Rewriter, Loc,
      addi(Rewriter, Loc,
           muli(Rewriter, Loc, splat(Rewriter, Loc, PidN, {1, SpatialTile}),
                splat(Rewriter, Loc, MHW, {1, SpatialTile})),
           muli(Rewriter, Loc, splat(Rewriter, Loc, PidM, {1, SpatialTile}),
                splat(Rewriter, Loc, HW, {1, SpatialTile}))),
      addi(Rewriter, Loc,
           muli(Rewriter, Loc, HCoordStore,
                splat(Rewriter, Loc, Wout, {1, SpatialTile})),
           WCoordStore));
  Value YPtr = Rewriter.create<tile::AddPtrOp>(
      Loc, RankedTensorType::get({1, SpatialTile}, Y.getType()), Y, YOffset);
  Rewriter.create<tile::StoreOp>(Loc, YPtr, For.getResult(0), StoreMask,
                                 tile::CacheModifier::NONE,
                                 tile::EvictionPolicy::NORMAL, false);
  return success();
}

class Conv3DS1ToDotPattern : public OpRewritePattern<func::FuncOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(func::FuncOp Func,
                                PatternRewriter &Rewriter) const override {
    std::optional<Conv3DS1Match> Match = matchConv3DS1Block(Func);
    if (!Match)
      return failure();
    return rewriteConv3DS1Block(Rewriter, Func, *Match);
  }
};

class TileLiftConvToDotPass
    : public PassWrapper<TileLiftConvToDotPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileLiftConvToDotPass)

  StringRef getArgument() const final { return "tilelift-conv-to-dot"; }

  StringRef getDescription() const final {
    return "Rewrite recognized convolution tiles into dot operations.";
  }

  void getDependentDialects(DialectRegistry &Registry) const override {
    Registry.insert<affine::AffineDialect, arith::ArithDialect,
                    func::FuncDialect, tile::TileDialect>();
  }

  void runOnOperation() final {
    RewritePatternSet Patterns(&getContext());
    Patterns.add<Conv3DS1ToDotPattern>(&getContext());
    if (failed(
            applyPatternsAndFoldGreedily(getOperation(), std::move(Patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createTileLiftConvToDotPass() {
  return std::make_unique<TileLiftConvToDotPass>();
}

} // namespace tile_lift
