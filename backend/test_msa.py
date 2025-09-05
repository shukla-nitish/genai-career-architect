"""
Test script for web-based interview QnA agent workflow.
Step 1: Analyze JD and get extracted topics.
Step 2: Add additional topics and generate QnA.
"""
import requests

BASE_URL = "http://127.0.0.1:8000"

JD = """About Logitech:\nHeadquartered in Lausanne, Switzerland, Logitech operates globally, developing and marketing personal peripherals for PC navigation, video communication, music, and smart homes. Their products include keyboards, mice, tablet accessories, headphones, webcams, Bluetooth speakers, and more.\n\nInternship Details:\n\nDesignation: AI/ML Intern\nNo. of Positions: 2\nDuration: 8 Months\nStipend: ₹35,000 per month\nLocation: Chennai\nMode of Work: Work from Office\nInterview Process: 2 Rounds – Technical & Behavioural (Online)\nKey Requirements:\n\nProficiency in Python, with experience in frameworks like TensorFlow/PyTorch.\nKnowledge of GPT models, LangChain, Vector Store technologies, and NLP concepts.\nExperience in data preprocessing, statistical analysis, algorithm design, and AI model optimization."""

def test_jd_analysis():
    print("Testing JD Analysis...")
    resp = requests.post(f"{BASE_URL}/interview/jd_analysis", json={"job_description": JD})
    print("Status:", resp.status_code)
    print("Extracted Topics:", resp.json().get("extracted_topics"))
    return resp.json().get("extracted_topics", [])

def test_qna_generation(extracted_topics, additional_topics=None):
    print("Testing QnA Generation...")
    if additional_topics is None:
        additional_topics = []
    payload = {
        "job_description": JD,
        "extracted_topics": extracted_topics,
        "additional_topics": additional_topics
    }
    resp = requests.post(f"{BASE_URL}/interview/qna", json=payload)
    print("Status:", resp.status_code)
    result = resp.json()
    print("QnA Script Keys:", list(result.get("final_qna_script", {}).keys()))
    return result

if __name__ == "__main__":
    topics = test_jd_analysis()
    # Simulate user adding topics via web
    more_topics = ["data engineering", "cloud deployment"]
    test_qna_generation(topics, more_topics)