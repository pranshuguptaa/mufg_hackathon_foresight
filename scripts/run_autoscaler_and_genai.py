import argparse
import glob
import json
from src.autoscaler.simulation import run_autoscaler_simulation
from src.genai.config_generator import RealCodeGenConfigGenerator


def process_actions_with_ai():
    print("\n🚀 (Part 2) Starting AI Configuration Generation...")
    print("-" * 70)
    action_files = glob.glob('action_*.json')
    if not action_files:
        print("🟡 No action_*.json files found to process.")
        return
    print(f"🔍 Found {len(action_files)} action files to process: {sorted(action_files)}")
    generator = RealCodeGenConfigGenerator()
    for action_file in sorted(action_files):
        print(f"\n--- Processing {action_file} ---")
        with open(action_file, 'r') as f:
            decision = json.load(f)
        print(f"▶️ Decision: {decision['action']} to {decision['instances']} instances.")
        config = generator.generate_configuration(
            decision, service_name="webapp-svc", base_image="nginx:1.21-alpine"
        )
        if config:
            generator.save_configuration(config)
    print("-" * 70)
    print("✅ (Part 2) AI configuration generation complete.")


def main():
    parser = argparse.ArgumentParser(description="Run autoscaler simulation and process actions with GenAI")
    parser.add_argument('--models', default='models', help='Directory with enhanced_secondary_model.pkl')
    parser.add_argument('--data', required=True, help='Path to high-frequency system dataset CSV')
    parser.add_argument('--limit', type=int, default=10, help='Max number of rows for simulation')
    args = parser.parse_args()

    run_autoscaler_simulation(args.models, args.data, limit=args.limit)
    process_actions_with_ai()


if __name__ == "__main__":
    main()
