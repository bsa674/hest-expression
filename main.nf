// Every step of the README, once per image model:
//
//   EMBED -> EVALUATE -> FIGURES
//        \            \-> VIEWER     (interactive page)
//         \------------\-> FIT_MODEL (model.npz for the API)
//
// `code` is a hash of the package. It is an input of every process so that
// -resume repeats the work after a code change instead of reusing old results.

process EMBED {
    tag "${model}"
    publishDir params.outdir, mode: 'copy'

    input:
    tuple val(model), path(root), val(code)

    output:
    tuple val(model), path("${model}")

    script:
    """
    ${params.python} -m hest_expression.embed --model ${model} --root ${root} \\
        --batch-size ${params.batch_size} --out ${model}
    """
}

process EVALUATE {
    tag "${model}"
    publishDir params.outdir, mode: 'copy'

    input:
    tuple val(model), path(embeddings), path(root), val(code)

    output:
    tuple val(model), path("ridge-${model}")

    script:
    """
    ${params.python} -m hest_expression.evaluate --embeddings ${embeddings} \\
        --root ${root} --out ridge-${model}
    """
}

process FIGURES {
    tag "${model}"
    publishDir "${params.outdir}/figures", mode: 'copy'

    input:
    tuple val(model), path(run), path(root), val(code)

    output:
    path '*.png'

    script:
    """
    ${params.python} -m hest_expression.plots --results ${run}/per_gene.csv \\
        --label "Ridge on ${model} embeddings" --out ridge_${model}_per_gene.png
    ${params.python} -m hest_expression.plots --results ${run}/per_gene.csv \\
        --map --root ${root} --out tissue_map_${model}.png
    """
}

process VIEWER {
    tag "${model}"
    publishDir params.outdir, mode: 'copy'

    input:
    tuple val(model), path(run), path(root), path(page), val(code)

    output:
    path "viewer-${model}"

    script:
    """
    mkdir viewer-${model}
    cp ${page} viewer-${model}/
    ${params.python} -m hest_expression.export_viz --run ${run} --root ${root} \\
        --out viewer-${model}/data.js
    """
}

process FIT_MODEL {
    tag "${model}"
    publishDir params.outdir, mode: 'copy'

    input:
    tuple val(model), path(embeddings), path(run), path(root), val(code)

    output:
    path "model-${model}"

    script:
    """
    ${params.python} -m hest_expression.export_model --embeddings ${embeddings} \\
        --run ${run} --root ${root} --out model-${model}
    """
}

workflow {
    main:
    def root = file(params.root, checkIfExists: true)
    def page = files("${projectDir}/app/{index.html,main.js,style.css}")
    def sources = files("${projectDir}/src/**.py") + [file("${projectDir}/uv.lock")]
    def code = sources.sort { it.toString() }.collect { it.text }.join('\n').md5()
    def models = channel.fromList(params.models.tokenize(','))

    if (params.embeddings) {
        embedded = models.map { model ->
            tuple(model, file("${params.embeddings}/${model}", checkIfExists: true))
        }
    }
    else {
        embedded = EMBED(models.map { model -> tuple(model, root, code) })
    }

    evaluated = EVALUATE(embedded.map { model, dir -> tuple(model, dir, root, code) })
    FIGURES(evaluated.map { model, run -> tuple(model, run, root, code) })
    VIEWER(evaluated.map { model, run -> tuple(model, run, root, page, code) })
    FIT_MODEL(
        embedded.join(evaluated).map { model, dir, run -> tuple(model, dir, run, root, code) }
    )
}
