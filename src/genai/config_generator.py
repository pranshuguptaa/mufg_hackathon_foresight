import re
import yaml
from datetime import datetime
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from typing import Optional


def clean_and_validate_yaml(generated_yaml: str, fallback_template: Optional[str] = None) -> str:
    try:
        start_index = generated_yaml.find("version:")
        if start_index == -1:
            raise yaml.YAMLError("Valid 'version:' tag not found in AI output.")
        cleaned_yaml = generated_yaml[start_index:]
        cleaned_yaml = re.sub(r'```(yaml|yml)?', '', cleaned_yaml).strip()
        cleaned_yaml = re.sub(r'^---\s*$', '', cleaned_yaml, flags=re.MULTILINE).strip()
        parsed = yaml.safe_load(cleaned_yaml)
        if isinstance(parsed, dict) and ('version' in parsed or 'services' in parsed):
            return yaml.dump(parsed, default_flow_style=False)
        else:
            raise yaml.YAMLError("YAML doesn't contain expected Docker Compose structure.")
    except yaml.YAMLError:
        if fallback_template:
            return fallback_template
        raise


class RealCodeGenConfigGenerator:
    def __init__(self, model_name: str = "Salesforce/codegen-350M-mono"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.generator = None
        self.initialized = False

    def initialize_model(self):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
                trust_remote_code=True
            )
            self.generator = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            self.initialized = True
        except Exception:
            self.initialized = False

    def _generate_with_real_codegen(self, prompt: str, max_new_tokens: int = 200, temperature: float = 0.2) -> Optional[str]:
        try:
            if not self.initialized:
                return None
            generated_texts = self.generator(
                prompt, max_new_tokens=max_new_tokens, temperature=temperature, do_sample=True,
                num_return_sequences=1, pad_token_id=self.tokenizer.eos_token_id, truncation=True
            )
            generated_code = generated_texts[0]['generated_text']
            return generated_code
        except Exception:
            return None

    def _create_fallback_scale_up_config(self, s_name: str, b_image: str, inst: int, conf: float):
        content = f"version: '3.8'\nservices:\n  {s_name}:\n    image: {b_image}\n    deploy:\n      replicas: {inst}\n    ports:\n      - \"80:80\"\n    networks:\n      - app-network\n\nnetworks:\n  app-network:\n    driver: bridge"
        return {"file_type": "docker-compose.yml", "content": content, "action": "scale_up", "instances": inst, "service": s_name, "generated_at": datetime.now().isoformat(), "confidence": conf, "model_used": "template"}

    def _create_fallback_scale_down_config(self, s_name: str, inst: int, conf: float):
        content = f"version: '3.8'\nservices:\n  {s_name}:\n    deploy:\n      replicas: {inst}"
        return {"file_type": "docker-compose.yml", "content": content, "action": "scale_down", "instances": inst, "service": s_name, "generated_at": datetime.now().isoformat(), "confidence": conf, "model_used": "template"}

    def _generate_scale_up_config(self, service_name: str, base_image: str, instances: int, confidence: float):
        prompt = f"""# Generate docker-compose.yaml for scaling up {service_name}
version: '3.8'
services:
  {service_name}:
    image: {base_image}
    deploy:
      replicas: {instances}
    ports:
      - "80:80"
    networks:
      - app-network
networks:
  app-network:
    driver: bridge"""
        generated_config = self._generate_with_real_codegen(prompt)
        fallback_template = prompt
        if generated_config:
            try:
                cleaned_config = clean_and_validate_yaml(generated_config, fallback_template)
                return {
                    "file_type": "docker-compose.yml", "content": cleaned_config, "action": "scale_up",
                    "instances": instances, "service": service_name, "generated_at": datetime.now().isoformat(),
                    "confidence": confidence, "model_used": self.model_name
                }
            except Exception:
                pass
        return self._create_fallback_scale_up_config(service_name, base_image, instances, confidence)

    def _generate_scale_down_config(self, service_name: str, instances: int, confidence: float):
        prompt = f"""# Generate docker-compose.yaml for scaling down {service_name}
version: '3.8'
services:
  {service_name}:
    deploy:
      replicas: {instances}"""
        generated_config = self._generate_with_real_codegen(prompt)
        fallback_template = prompt
        if generated_config:
            try:
                cleaned_config = clean_and_validate_yaml(generated_config, fallback_template)
                return {
                    "file_type": "docker-compose.yml", "content": cleaned_config, "action": "scale_down",
                    "instances": instances, "service": service_name, "generated_at": datetime.now().isoformat(),
                    "confidence": confidence, "model_used": self.model_name
                }
            except Exception:
                pass
        return self._create_fallback_scale_down_config(service_name, instances, confidence)

    def generate_configuration(self, scaling_action: dict, service_name: str = "webapp-svc", base_image: str = "nginx:1.21-alpine"):
        if not self.initialized:
            self.initialize_model()
        if not self.initialized:
            action_type = scaling_action.get('action')
            instances = scaling_action.get('instances')
            confidence = scaling_action.get('confidence', 0.0)
            if action_type == 'scale-up':
                return self._create_fallback_scale_up_config(service_name, base_image, instances, confidence)
            elif action_type == 'scale-down':
                return self._create_fallback_scale_down_config(service_name, instances, confidence)
            return None
        action_type = scaling_action.get('action')
        instances = scaling_action.get('instances')
        confidence = scaling_action.get('confidence', 0.95)
        if action_type == 'scale-up':
            return self._generate_scale_up_config(service_name, base_image, instances, confidence)
        elif action_type == 'scale-down':
            return self._generate_scale_down_config(service_name, instances, confidence)
        return None

    def save_configuration(self, config_data: dict, filename: Optional[str] = None):
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            extension = config_data['file_type'].split('.')[-1]
            filename = f"gen_{config_data['action']}_{config_data['service']}_{timestamp}.{extension}"
        try:
            with open(filename, 'w') as f:
                f.write(config_data['content'])
            print(f"✅ Configuration saved to: {filename} (using: {config_data['model_used']})")
            return filename
        except Exception as e:
            print(f"❌ Error saving configuration: {e}")
            return None
