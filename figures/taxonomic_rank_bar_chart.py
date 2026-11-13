import argparse
import json
import os
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path


RANK_LEVELS = {
    "domain": 1,
    "kingdom": 2,
    "phylum": 3,
    "class": 4,
    "order": 5,
    "family": 6,
    "genus": 7,
    "species": 8,
}


def analyze_specificity_with_species(pairs):
    ignore_levels = {'m', 'sp', 'g', 'f', 'o', 'c', 'p', 'k', 'd'}
    specificity_data = {}

    for _, species in pairs:
        # Split the taxonomy string and ignore the first entry (morphology)
        taxonomy_levels = species.split('-')[1:]  # Skip morphology
        # Count levels that are not in the ignore set
        specificity_level = len([level for level in taxonomy_levels if level.lower() not in ignore_levels])

        # Store species for each specificity level
        if specificity_level not in specificity_data:
            specificity_data[specificity_level] = []
        specificity_data[specificity_level].append(species)

    return specificity_data


def analyze_linnaeus475(file_path):
    with open(file_path, encoding="utf-8") as file:
        classes = json.load(file)["classes"]

    specificity_data = defaultdict(list)
    for record in classes:
        taxonomic_lineage = [
            taxon for taxon in record.get("lineage", []) if taxon.get("rank") != "label"
        ]
        deepest_rank = taxonomic_lineage[-1]["rank"] if taxonomic_lineage else None
        specificity_data[RANK_LEVELS.get(deepest_rank, 0)].append(record["className"])

    return specificity_data


def has_morphology(class_name):
    return class_name.split("-", 1)[0].strip().lower() != "m"


def plot_taxonomic_rank_bar_chart(specificity_data, output_path, show=False):
    # Ensure we have all levels 0..8, even if some are empty
    levels = list(range(0, 9))
    counts = [len(specificity_data.get(lvl, [])) for lvl in levels]
    morphology_counts = [
        sum(has_morphology(class_name) for class_name in specificity_data.get(level, []))
        for level in levels
    ]
    taxonomy_counts = [total - morphology for total, morphology in zip(counts, morphology_counts)]

    labels = {
        0: "Misc.",
        1: "Domain",
        2: "Kingdom",
        3: "Phylum",
        4: "Class",
        5: "Order",
        6: "Family",
        7: "Genus",
        8: "Species",
    }

    plt.figure(figsize=(12, 6))
    plt.ylim(0, max(counts) * 1.15)  # 15% headroom


    plt.bar(
        levels,
        taxonomy_counts,
        width=0.6,
        color="#0072B2",
        edgecolor="white",
        linewidth=1.2,
        label="Taxonomy only",
    )
    plt.bar(
        levels,
        morphology_counts,
        width=0.6,
        bottom=taxonomy_counts,
        color="#D55E00",
        edgecolor="white",
        linewidth=1.2,
        label="Morphology-specific",
    )

    for i, count in enumerate(counts):
        plt.text(i, count + 2, str(count), ha='center', fontsize=16)
        if taxonomy_counts[i]:
            plt.text(
                i,
                taxonomy_counts[i] / 2,
                str(taxonomy_counts[i]),
                ha="center",
                va="center",
                color="white",
                fontsize=13,
                fontweight="bold",
            )
        if morphology_counts[i]:
            plt.text(
                i,
                taxonomy_counts[i] + morphology_counts[i] / 2,
                str(morphology_counts[i]),
                ha="center",
                va="center",
                color="white",
                fontsize=13,
                fontweight="bold",
            )

    plt.xlabel("Taxonomic Rank", fontsize=18)
    plt.ylabel("Frequency", fontsize=18)
    # plt.title("Distribution of Taxonomic Ranks of Classes", fontsize=20)

    plt.xticks(levels, [labels[l] for l in levels], rotation=45, ha="right", fontsize=16)
    plt.yticks(fontsize=16)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.legend(fontsize=14, frameon=False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=600)
    if show:
        plt.show()
    plt.close()
        
def extract_pairs(file_path):
    pairs = []
    with open(file_path, 'r') as file:
        lines = [line.strip() for line in file if line.strip()]  # Remove blank lines and strip whitespace
        
        species = []
        paths = []
        print("Extracting Pairs")

        for idx, line in enumerate(lines):
            if idx % 2 == 0:
                paths.append(line)
            else:
                species.append(line)

        # Find duplicates in 'species'
        species_duplicates = [item for item in species if species.count(item) > 1]

        # Find duplicates in 'paths'
        paths_duplicates = [item for item in paths if paths.count(item) > 1]

        # Convert to set to get unique duplicates
        species_duplicates = set(species_duplicates)
        paths_duplicates = set(paths_duplicates)

        for i in range(0, len(lines), 2):  # Process lines in pairs
            path = lines[i]
            species = lines[i + 1]
            pairs.append((path, species))

        # Dictionary to store species as keys and associated paths as values
        species_to_paths = defaultdict(list)

        # Populate the dictionary
        for idx, line in enumerate(lines):
            if idx % 2 == 0:
                path = line.strip()
            else:
                species_name = line.strip()
                species_to_paths[species_name].append(path)

        # Find duplicates and their associated paths
        duplicates_with_paths = {species: paths for species, paths in species_to_paths.items() if len(paths) > 1}

        # Print results
        print("Duplicates and their associated paths (sorted by number of paths):")
        for species, paths in sorted(duplicates_with_paths.items(), key=lambda item: len(item[1]), reverse=True):
            print(f"Species: {species}, Associated Paths: {len(paths)}")
            for path in paths:

                path1 = "C:\\Users\\anonymized\\projects\\harbor-branch-plankton-classification\\datasets\\"
                path2 = "C:\\Users\\anonymized\\projects\\harbor-branch-plankton-classification\\datasets-preprocessed\\"
                path3 = "D:\\combined561-10samples\\"
                path4 = "D:\\projects\\harbor-branch-plankton-classification\\datasets\\"
                edit1 = "-preprocessed"
                edit2 = "\\"
                edit3 = "--"
                modified_path = path.replace(path1,"").replace(path2,"").replace(path3,"").replace(path4,"")
                modified_path = modified_path.replace(edit1,"").replace(edit2,"-").replace("_","-").replace("\n", "").replace(edit3,"-").replace(" ","-").lower()

                print(f"  - Path: {modified_path}")

    return pairs

def main():
    repository_root = Path(__file__).resolve().parent.parent
    default_input = repository_root / "publication-inputs" / "linnaeus475.json"
    default_output = repository_root / "publication-figures" / "linnaeus475_taxonomic_distribution.png"

    parser = argparse.ArgumentParser(description="Plot model-class frequency by deepest taxonomic rank.")
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if args.input.suffix.lower() == ".json":
        specificity_data = analyze_linnaeus475(args.input)
    else:
        specificity_data = analyze_specificity_with_species(extract_pairs(args.input))

    labels = ["Misc.", "Domain", "Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]
    counts = [len(specificity_data.get(level, [])) for level in range(9)]
    if sum(counts) == 0:
        raise ValueError(f"No classes found in {args.input}")

    print(f"Classes: {sum(counts)}")
    for label, count in zip(labels, counts):
        print(f"{label}: {count}")

    plot_taxonomic_rank_bar_chart(specificity_data, args.output, args.show)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
