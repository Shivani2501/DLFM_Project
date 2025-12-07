"""
Generate "Cheap Decisions" plots like Figure 2 from the DataDecide paper.
Shows pairwise decision accuracy when predicting best recipe at target compute
using evaluations at smaller compute budgets.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import argparse
from pathlib import Path
from itertools import combinations

# Model sizes and their compute (FLOPs)
MODEL_COMPUTE = {
    '4M': 1.4e17,
    '6M': 2.2e17,
    '8M': 3.1e17,
    '10M': 3.6e17,
    '14M': 5.1e17,
    '16M': 5.7e17,
    '20M': 4.3e17,
    '60M': 1.3e18,
    '90M': 2.2e18,
    '150M': 3.5e18,
    '300M': 7.4e18,
    '530M': 1.3e19,
    '750M': 1.6e19,
    '1B': 2.8e19,
}

SIZE_ORDER = ['4M', '6M', '8M', '10M', '14M', '16M', '20M', '60M', '90M', 
              '150M', '300M', '530M', '750M', '1B']

# Colors for different model sizes
SIZE_COLORS = {
    '10M': '#bcbd22',
    '60M': 'teal',
    '150M': '#1f77b4',
    '1B': '#9467bd'
}


def compute_pairwise_accuracy(df, metric, task, eval_size, target_size='1B'):
    """
    Compute pairwise decision accuracy: given two recipes, can we predict
    which performs better at target_size using evaluations at eval_size?
    
    Returns: accuracy (0-1), proportion of target compute
    """
    # Get performance at eval size
    eval_df = df[(df['size'] == eval_size) & (df['task'] == task)]
    if len(eval_df) == 0:
        return None, None
    
    # Get performance at target size
    target_df = df[(df['size'] == target_size) & (df['task'] == task)]
    if len(target_df) == 0:
        return None, None
    
    # Get common recipes
    eval_recipes = set(eval_df['recipe'].unique())
    target_recipes = set(target_df['recipe'].unique())
    common_recipes = eval_recipes & target_recipes
    
    if len(common_recipes) < 2:
        return None, None
    
    # Create rankings
    eval_ranking = eval_df.groupby('recipe')[metric].mean().to_dict()
    target_ranking = target_df.groupby('recipe')[metric].mean().to_dict()
    
    # Filter to common recipes
    eval_ranking = {r: v for r, v in eval_ranking.items() if r in common_recipes}
    target_ranking = {r: v for r, v in target_ranking.items() if r in common_recipes}
    
    # Compute pairwise accuracy
    correct = 0
    total = 0
    
    for recipe1, recipe2 in combinations(common_recipes, 2):
        # What does eval_size predict?
        eval_prefers_1 = eval_ranking[recipe1] > eval_ranking[recipe2]
        
        # What's true at target_size?
        target_prefers_1 = target_ranking[recipe1] > target_ranking[recipe2]
        
        # Are they the same?
        if eval_prefers_1 == target_prefers_1:
            correct += 1
        total += 1
    
    accuracy = correct / total if total > 0 else 0.5
    
    # Compute proportion of target compute
    proportion = MODEL_COMPUTE[eval_size] / MODEL_COMPUTE[target_size]
    
    return accuracy, proportion


def generate_cheap_decisions_plot(df, output_dir, metric='primary_metric', target_size='1B'):
    """Generate the full multi-panel cheap decisions plot"""
    
    # Get unique tasks
    tasks = sorted(df['task'].unique())
    
    # Create subplot grid
    n_tasks = len(tasks)
    n_cols = min(5, n_tasks)
    n_rows = (n_tasks + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
    if n_tasks == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_rows > 1 else axes
    
    # Get available sizes
    available_sizes = [s for s in SIZE_ORDER if s in df['size'].unique() and s != target_size]
    
    for idx, task in enumerate(tasks):
        ax = axes[idx]
        
        # Compute pairwise accuracy for each size
        results = []
        for eval_size in available_sizes:
            acc, prop = compute_pairwise_accuracy(df, metric, task, eval_size, target_size)
            if acc is not None:
                results.append({
                    'size': eval_size,
                    'accuracy': acc,
                    'proportion': prop * 100  # Convert to percentage
                })
        
        if not results:
            ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center')
            ax.set_title(task)
            continue
        
        results_df = pd.DataFrame(results)
        
        # Plot each size
        for size in results_df['size'].unique():
            size_data = results_df[results_df['size'] == size]
            color = SIZE_COLORS.get(size, 'gray')
            
            # Plot points
            ax.scatter(size_data['proportion'], size_data['accuracy'], 
                      s=100, alpha=0.7, color=color, label=size, 
                      edgecolors='black', linewidth=1)
        
        # Add baseline (random guessing = 0.5)
        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, linewidth=1, label='Random')
        
        # Formatting
        ax.set_xlabel('Proportion of Target Compute (%)', fontsize=10)
        ax.set_ylabel('Pairwise Accuracy', fontsize=10)
        ax.set_title(task.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        ax.set_xlim(0, 105)
        ax.set_ylim(0.4, 1.05)
        ax.grid(True, alpha=0.3)
        
        # Only show legend on first subplot
        if idx == 0:
            ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
    
    # Hide unused subplots
    for idx in range(len(tasks), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    # Save
    output_path = Path(output_dir) / f'cheap_decisions_{metric}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    
    output_path_pdf = Path(output_dir) / f'cheap_decisions_{metric}.pdf'
    plt.savefig(output_path_pdf, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path_pdf}")
    
    plt.close()


def generate_summary_table(df, output_dir, metric='primary_metric', target_size='1B'):
    """Generate a summary table of pairwise accuracies"""
    
    tasks = sorted(df['task'].unique())
    available_sizes = [s for s in SIZE_ORDER if s in df['size'].unique() and s != target_size]
    
    summary_data = []
    
    for task in tasks:
        row = {'Task': task}
        for eval_size in available_sizes:
            acc, prop = compute_pairwise_accuracy(df, metric, task, eval_size, target_size)
            if acc is not None:
                row[f'{eval_size}'] = f'{acc:.3f}'
                row[f'{eval_size}_prop'] = f'{prop*100:.1f}%'
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save
    output_path = Path(output_dir) / f'pairwise_accuracy_summary_{metric}.csv'
    summary_df.to_csv(output_path, index=False)
    print(f"\nSaved summary: {output_path}")
    
    # Print to console
    print("\nPairwise Decision Accuracy Summary:")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)


def generate_aggregate_plot(df, output_dir, metric='primary_metric', target_size='1B'):
    """Generate a single aggregated plot across all tasks"""
    
    tasks = sorted(df['task'].unique())
    available_sizes = [s for s in SIZE_ORDER if s in df['size'].unique() and s != target_size]
    
    plt.figure(figsize=(10, 6))
    
    # Aggregate across all tasks
    for eval_size in available_sizes:
        accuracies = []
        proportions = []
        
        for task in tasks:
            acc, prop = compute_pairwise_accuracy(df, metric, task, eval_size, target_size)
            if acc is not None:
                accuracies.append(acc)
                proportions.append(prop * 100)
        
        if accuracies:
            avg_acc = np.mean(accuracies)
            avg_prop = np.mean(proportions)
            std_acc = np.std(accuracies)
            
            color = SIZE_COLORS.get(eval_size, 'gray')
            
            plt.scatter(avg_prop, avg_acc, s=200, alpha=0.7, color=color, 
                       label=eval_size, edgecolors='black', linewidth=2)
            
            # Add error bars
            plt.errorbar(avg_prop, avg_acc, yerr=std_acc, fmt='none', 
                        color=color, alpha=0.5, capsize=5)
    
    plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, linewidth=2, label='Random')
    
    plt.xlabel('Proportion of Target Compute (%)', fontsize=12)
    plt.ylabel('Average Pairwise Accuracy', fontsize=12)
    plt.title(f'Aggregate Decision Accuracy (Target: {target_size})', 
             fontsize=14, fontweight='bold')
    plt.xlim(0, 105)
    plt.ylim(0.4, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='lower right', fontsize=10, framealpha=0.9)
    plt.tight_layout()
    
    # Save
    output_path = Path(output_dir) / f'cheap_decisions_aggregate_{metric}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved aggregate: {output_path}")
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Generate cheap decisions plots from evaluation results'
    )
    parser.add_argument('--results-file', type=str, required=True,
                       help='Path to results.jsonl file')
    parser.add_argument('--output-dir', type=str, default='./cheap_decisions_plots',
                       help='Output directory for plots')
    parser.add_argument('--metric', type=str, default='primary_metric',
                       help='Metric to use for comparisons')
    parser.add_argument('--target-size', type=str, default='1B',
                       help='Target model size to predict')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading results...")
    df = pd.read_json(args.results_file, lines=True)
    df = df[df[args.metric].notna()]  # Remove errors
    
    print(f"Loaded {len(df)} evaluations")
    print(f"  Recipes: {df['recipe'].nunique()}")
    print(f"  Sizes: {df['size'].nunique()}")
    print(f"  Tasks: {df['task'].nunique()}")
    print()
    
    print("Generating cheap decisions plots...")
    generate_cheap_decisions_plot(df, output_dir, metric=args.metric, 
                                  target_size=args.target_size)
    
    print("\nGenerating aggregate plot...")
    generate_aggregate_plot(df, output_dir, metric=args.metric,
                           target_size=args.target_size)
    
    print("\nGenerating summary table...")
    generate_summary_table(df, output_dir, metric=args.metric,
                          target_size=args.target_size)
    
    print("\n" + "=" * 80)
    print("✓ All plots generated successfully!")
    print(f"  Output directory: {output_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()