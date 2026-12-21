using Deblurring
using Documenter: Documenter, HTML, deploydocs, makedocs
using DocumenterCitations: CitationBibliography

const REPOSITORY = Documenter.Remotes.GitHub("Orangeplane28", "Deblurring")

makedocs(;
    sitename="Deblurring.jl",
    modules=[Deblurring],
    repo=REPOSITORY,
    format=HTML(;
        canonical="https://orangeplane28.github.io/Deblurring", edit_link="main"
    ),
    plugins=[CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style=:numeric)],
    checkdocs=:exports,
    pages=[
        "Home" => "index.md",
        "Getting started" => "getting_started.md",
        "Blur model and conventions" => "conventions.md",
        "Methods" => [
            "Wiener" => "methods/wiener.md",
            "Hyper-Laplacian" => "methods/hyper_laplacian.md",
            "PAM" => "methods/pam.md",
        ],
        "Large images" => "large_images.md",
        "Running on a GPU" => "gpu.md",
        "Derivations and proofs" => "derivations.md",
        "Optimisations" => "optimisations.md",
        "Experiments" => [
            "Design" => "experiment_design.md",
            "Results" => "results.md",
            "Images" => "images.md",
        ],
        "Adding a method" => "adding_a_method.md",
        "API" => "api.md",
        "References" => "references.md",
    ],
)

deploydocs(; repo="github.com/Orangeplane28/Deblurring", devbranch="main")
