#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import math
from itertools import combinations
from termcolor import colored

# Configuration variables
INPUT_CSV = "pi_digits.csv"
OUTPUT_CSV = "pi_digits_combinations.csv"
N = 20  # Total number of items
K = 10  # Number of items to choose (C(20,10) = 184,756 unique combinations)
ENCODING = "utf-8"

def get_combination_by_index(n, k, index):
    """
    Get the kth combination (in lexicographic order) of k items from n items.
    Returns a tuple of indices that are selected.
    """
    all_combinations = list(combinations(range(n), k))
    if index < len(all_combinations):
        return all_combinations[index]
    return None

def combination_to_binary_string(combination, n):
    """
    Convert a combination (tuple of indices) to a binary string of length n.
    Example: combination (0, 2, 4) with n=5 -> "10101"
    """
    binary_list = ['0'] * n
    for idx in combination:
        binary_list[idx] = '1'
    return ''.join(binary_list)

def main():
    print(colored("Starting conversion to combination-based CSV...", "cyan"))
    
    # Calculate total number of combinations
    total_combinations = math.comb(N, K)
    print(colored(f"Using N={N}, K={K}", "yellow"))
    print(colored(f"Total combinations (C({N},{K})): {total_combinations:,}", "green"))
    
    # Generate all combinations upfront for efficient lookup
    print(colored("Generating all combinations...", "yellow"))
    all_combinations = list(combinations(range(N), K))
    print(colored(f"Generated {len(all_combinations):,} combinations", "green"))
    
    # Read the input CSV
    print(colored(f"Reading digits from {INPUT_CSV}...", "yellow"))
    positions_and_digits = []
    try:
        with open(INPUT_CSV, "r", encoding=ENCODING) as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                position = int(row['position'])
                digit_value = row['value']
                positions_and_digits.append((position, digit_value))
    except FileNotFoundError:
        print(colored(f"Error: {INPUT_CSV} not found!", "red"))
        print(colored("Trying to read from digits.txt instead...", "yellow"))
        # Fallback: read directly from digits.txt
        try:
            with open("digits.txt", "r", encoding=ENCODING) as file:
                content = file.read().strip()
                if content.startswith("3."):
                    content = content[2:]
                elif content.startswith("3"):
                    content = content[1:]
                digits = ''.join(char for char in content if char.isdigit())
                positions_and_digits = [(i+1, d) for i, d in enumerate(digits)]
        except Exception as e:
            print(colored(f"Error reading digits.txt: {e}", "red"))
            return
    except Exception as e:
        print(colored(f"Error reading CSV: {e}", "red"))
        return
    
    total_digits = len(positions_and_digits)
    print(colored(f"Found {total_digits:,} digits to process", "green"))
    
    # Create output CSV
    print(colored(f"Writing combination-based CSV to {OUTPUT_CSV}...", "yellow"))
    try:
        with open(OUTPUT_CSV, "w", newline="", encoding=ENCODING) as csvfile:
            writer = csv.writer(csvfile)
            
            # Write header
            writer.writerow(["combination_binary", "digit_value"])
            
            # Process each position
            for idx, (position, digit_value) in enumerate(positions_and_digits):
                # Map position to combination index (0-indexed, unique for each position)
                combination_index = position - 1
                
                # Ensure we don't exceed available combinations
                if combination_index >= total_combinations:
                    print(colored(f"Warning: Position {position} exceeds available combinations ({total_combinations}). Using modulo.", "yellow"))
                    combination_index = combination_index % total_combinations
                
                # Get the combination
                combination = all_combinations[combination_index]
                
                # Convert to binary string
                binary_representation = combination_to_binary_string(combination, N)
                
                # Write to CSV
                writer.writerow([binary_representation, digit_value])
                
                # Progress indicator
                if (idx + 1) % 10000 == 0:
                    print(colored(f"Processed {idx + 1:,} digits...", "blue"))
        
        print(colored(f"Successfully created {OUTPUT_CSV} with {total_digits:,} rows!", "green"))
        print(colored("Conversion complete!", "cyan"))
        
    except Exception as e:
        print(colored(f"Error writing CSV: {e}", "red"))
        return

if __name__ == "__main__":
    main()

