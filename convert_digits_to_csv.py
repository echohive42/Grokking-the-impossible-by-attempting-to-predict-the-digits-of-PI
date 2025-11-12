#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
from termcolor import colored

# Configuration variables
INPUT_FILE = "digits.txt"
OUTPUT_FILE = "pi_digits.csv"
ENCODING = "utf-8"

def main():
    print(colored("Starting conversion of Pi digits to CSV...", "cyan"))
    
    # Read the digits file
    print(colored(f"Reading digits from {INPUT_FILE}...", "yellow"))
    try:
        with open(INPUT_FILE, "r", encoding=ENCODING) as file:
            content = file.read().strip()
    except FileNotFoundError:
        print(colored(f"Error: {INPUT_FILE} not found!", "red"))
        return
    except Exception as e:
        print(colored(f"Error reading file: {e}", "red"))
        return
    
    # Remove "3." if present at the start, and strip whitespace/newlines
    if content.startswith("3."):
        content = content[2:]
    elif content.startswith("3"):
        content = content[1:]
    
    # Remove all whitespace and non-digit characters
    digits = ''.join(char for char in content if char.isdigit())
    
    total_digits = len(digits)
    print(colored(f"Found {total_digits:,} decimal digits", "green"))
    
    # Create CSV file
    print(colored(f"Writing CSV to {OUTPUT_FILE}...", "yellow"))
    try:
        with open(OUTPUT_FILE, "w", newline="", encoding=ENCODING) as csvfile:
            writer = csv.writer(csvfile)
            
            # Write header
            writer.writerow(["position", "value"])
            
            # Write each digit with its position
            for position, digit in enumerate(digits, start=1):
                writer.writerow([position, digit])
                
                # Progress indicator for large files
                if position % 10000 == 0:
                    print(colored(f"Processed {position:,} digits...", "blue"))
        
        print(colored(f"Successfully created {OUTPUT_FILE} with {total_digits:,} rows!", "green"))
        print(colored("Conversion complete!", "cyan"))
        
    except Exception as e:
        print(colored(f"Error writing CSV: {e}", "red"))
        return

if __name__ == "__main__":
    main()

