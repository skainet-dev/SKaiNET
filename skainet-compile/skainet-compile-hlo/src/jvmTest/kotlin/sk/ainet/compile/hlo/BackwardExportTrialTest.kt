package sk.ainet.compile.hlo

import sk.ainet.lang.graph.DefaultGradientTape
import sk.ainet.lang.graph.DefaultGraphExecutionContext
import sk.ainet.lang.tape.toComputeGraph
import sk.ainet.lang.tensor.Shape
import sk.ainet.lang.tensor.Tensor
import sk.ainet.lang.tensor.withRequiresGrad
import sk.ainet.lang.types.FP32
import java.io.File
import kotlin.test.Test

/** Trial: record the backward pass of a cross-entropy on log-softmax and export forward and backward as one module. */
class BackwardExportTrialTest {

    @Test
    fun trial() {
        val dataFactory = sk.ainet.lang.tensor.data.DenseTensorDataFactory()
        val computeGraph = sk.ainet.lang.graph.DefaultComputeGraph()
        val ctx = DefaultGraphExecutionContext(
            baseOps = sk.ainet.exec.tensor.ops.DefaultCpuOps(dataFactory),
            phase = sk.ainet.context.Phase.TRAIN,
            tensorDataFactory = dataFactory,
            createTapeFactory = { _ -> DefaultGradientTape(true) },
            computeGraph = computeGraph,
            baseSink = sk.ainet.lang.trace.GraphSink(computeGraph),
        )
        val x = ctx.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, floatArrayOf(9f, -9f, -9f, 2f, 1f, 0f)).withRequiresGrad()
        val oneHot = ctx.fromFloatArray<FP32, Float>(Shape(2, 3), FP32::class, floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f))
        val xId = ctx.session.refOf(x as Tensor<*, *>).id
        val hotId = ctx.session.refOf(oneHot as Tensor<*, *>).id

        var gradient: Tensor<FP32, Float>? = null
        val (tape, loss) = ctx.record {
            val t = ctx.currentTape as DefaultGradientTape
            t.recordBackwardPass = true
            val logP = ctx.ops.logSoftmax(x, 1)
            val picked = ctx.ops.multiply(logP, oneHot)
            val l = ctx.ops.mulScalar(ctx.ops.sum(picked, null), -1.0)
            gradient = t.computeGradients(targets = listOf(l), sources = listOf(x)).getValue(x)
            l
        }
        println("TRIAL loss=${loss!!.data.copyToFloatArray().toList()} grad=${gradient!!.data.copyToFloatArray().toList()}")
        val graph = tape!!.toComputeGraph(synthesizeExternalInputs = true, inputTensorIds = setOf(xId, hotId))
        println("TRIAL nodes=${graph.nodes.size} ops=${graph.nodes.map { it.operation.name }}")
        val mlir = StableHloConverterFactory.createExtended().convert(graph, "ce_forward_backward").content
        System.getenv("HLO_IREE_DUMP_DIR")?.let { File(it).mkdirs(); File(it, "ce_forward_backward.mlir").writeText(mlir) }
        println("TRIAL mlir lines=${mlir.lines().size}")
        println(mlir.lines().joinToString("\n") { "TRIAL| " + it.take(230) })
    }
}
