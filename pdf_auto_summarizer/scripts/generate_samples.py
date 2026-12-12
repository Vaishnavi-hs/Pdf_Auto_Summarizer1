"""Generate authentic multi-page Unicode sample PDFs in English, Kannada, Hindi, Tamil, and Telugu.

Uses ReportLab with bundled Noto Sans Unicode TTF fonts so every sample PDF embeds a clean
ToUnicode CMap and extracts 100% faithfully with PyMuPDF across all five supported languages.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Dict, List

import pymupdf as fitz
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

SCRIPT_DIR = Path(__file__).resolve().parent
APP_ROOT = SCRIPT_DIR.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.config import SAMPLES_DIR, resolve_font_path


SAMPLE_CONTENT: List[Dict] = [
    {
        "language": "English",
        "output": SAMPLES_DIR / "english" / "renewable_microgrid_architecture.pdf",
        "title": "Grid Modernization and Microgrid Storage Architecture",
        "subtitle": "Technical Synthesis Report — Distributed Energy Resources, Storage Dispatch, and Resilience",
        "pages": [
            {
                "heading": "1. Executive Context and Grid Transition",
                "paragraphs": [
                    "Modern electrical distribution networks are undergoing a structural shift from centralized, one-directional fossil generation toward distributed, bidirectional renewable energy architectures. Rapid cost declines in utility-scale solar photovoltaics and modular lithium iron phosphate battery energy storage systems have enabled industrial campuses, hospitals, and municipal districts to deploy resilient microgrids.",
                    "Unlike conventional feeders that rely solely on synchronous thermal turbines for rotational inertia, inverter-based resources require advanced grid-forming control algorithms to regulate frequency and voltage during transient disturbances. Grid-forming inverters synthesize a stable internal voltage phasor, enabling seamless islanding when upstream utility faults occur.",
                    "Field deployments across coastal and arid regions demonstrate that pairing 4-hour battery storage with rooftop and carport solar reduces peak transformer loading by 28 to 41 percent while deferring expensive substation upgrades for up to a decade.",
                ],
                "highlights": [
                    "Definition — Microgrid: A localized group of electricity sources and loads that normally operates connected to the main grid but can disconnect and function autonomously during outages.",
                    "Definition — Grid-Forming Inverter (GFM): Power electronics capable of establishing grid voltage and frequency independently without relying on an external synchronous reference.",
                ],
            },
            {
                "heading": "2. Hybrid Storage Dispatch and Control Telemetry",
                "paragraphs": [
                    "Effective microgrid operation depends on hierarchical energy management systems that coordinate millisecond-level primary frequency response with day-ahead economic dispatch. Model predictive control algorithms ingest solar irradiance forecasts, tariff schedules, and battery state-of-health curves to optimize charge and discharge cycles.",
                    "Thermal management and depth-of-discharge limits remain critical determinants of asset longevity. Limiting routine cycling between 15 percent and 85 percent state of charge extends lithium iron phosphate pack life beyond 6,000 cycles, lowering levelized cost of storage by nearly 22 percent over a fifteen-year operating horizon.",
                    "For facilities requiring multi-day backup during severe storms, hybrid architectures combine short-duration electrochemical batteries with long-duration thermal storage or clean hydrogen fuel cells. Automated load-shedding relays classify circuits into critical, priority, and deferrable tiers to protect life-safety loads first.",
                ],
                "highlights": [
                    "Key Finding: Hierarchical control reduces renewable curtailment by 34 percent compared to static time-of-use battery scheduling.",
                    "Key Finding: Standardizing IEEE 2030.5 and SunSpec Modbus telemetry cuts commissioning time across multi-vendor inverters by half.",
                ],
            },
            {
                "heading": "3. Economic Resilience, Cybersecurity, and Policy Roadmap",
                "paragraphs": [
                    "Value stacking allows microgrid operators to combine retail demand-charge management, utility demand-response incentives, and avoided outage losses into a bankable capital recovery model. Healthcare campuses report avoided outage costs exceeding 180,000 USD per major grid event when critical surgical and cold-chain loads remain energized.",
                    "Because distributed energy controllers communicate across IP networks, defense-in-depth cybersecurity is mandatory. Network segmentation, mutually authenticated TLS certificates, hardware root-of-trust firmware verification, and continuous anomaly detection protect distributed assets from coordinated command injection.",
                    "Looking ahead to 2030, regulators are adopting dynamic operating envelopes that allocate real-time export capacity based on local feeder headroom. Combined with standardized interconnection testing, these policies position community microgrids as foundational pillars of climate-resilient electrical infrastructure.",
                ],
                "highlights": [
                    "Recommendation 1: Mandate grid-forming capability and black-start verification for critical public-facility storage procurements.",
                    "Recommendation 2: Pair interconnection reform with transparent hosting-capacity maps to accelerate clean-energy deployment.",
                ],
            },
        ],
    },
    {
        "language": "Kannada",
        "output": SAMPLES_DIR / "kannada" / "karnataka_sustainable_agriculture.pdf",
        "title": "ಕರ್ನಾಟಕದಲ್ಲಿ ಸುಸ್ಥಿರ ಕೃಷಿ ಮತ್ತು ಜಲ ಸಂರಕ್ಷಣೆ",
        "subtitle": "ತಾಂತ್ರಿಕ ವರದಿ — ಸೂಕ್ಷ್ಮ ನೀರಾವರಿ, ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಮತ್ತು ರೈತ ಸಹಕಾರಿ ವ್ಯವಸ್ಥೆಗಳು",
        "pages": [
            {
                "heading": "೧. ಕರ್ನಾಟಕದ ಕೃಷಿ ಹಿನ್ನೆಲೆ ಮತ್ತು ಜಲ ಸವಾಲುಗಳು",
                "paragraphs": [
                    "ಕರ್ನಾಟಕ ರಾಜ್ಯದ ಆರ್ಥಿಕತೆಯಲ್ಲಿ ಕೃಷಿಯು ಅತ್ಯಂತ ಪ್ರಮುಖ ಪಾತ್ರವನ್ನು ವಹಿಸುತ್ತದೆ. ರಾಜ್ಯದ ಬಹುಪಾಲು ಕೃಷಿ ಭೂಮಿಯು ಮಳೆಯಾಶ್ರಿತವಾಗಿದ್ದು, ಅನಿಶ್ಚಿತ ಮಾನ್ಸೂನ್ ಮತ್ತು ಅಂತರ್ಜಲ ಮಟ್ಟದ ಕುಸಿತವು ರೈತರಿಗೆ ದೊಡ್ಡ ಸವಾಲಾಗಿದೆ. ಸುಸ್ಥಿರ ಕೃಷಿ ಪದ್ಧತಿಗಳನ್ನು ಅಳವಡಿಸಿಕೊಳ್ಳುವುದರಿಂದ ಬೆಳೆ ಉತ್ಪಾದಕತೆಯನ್ನು ಹೆಚ್ಚಿಸುವುದರ ಜೊತೆಗೆ ನೈಸರ್ಗಿಕ ಸಂಪನ್ಮೂಲಗಳನ್ನು ಸಂರಕ್ಷಿಸಬಹುದು.",
                    "ಸಾಂಪ್ರದಾಯಿಕ ಕಾಲುವೆ ನೀರಾವರಿ ಪದ್ಧತಿಯಲ್ಲಿ ಶೇಕಡಾ ೪೦ ಕ್ಕಿಂತ ಹೆಚ್ಚು ನೀರು ಆವಿಯಾಗುವಿಕೆ ಮತ್ತು ಸೋರಿಕೆಯಿಂದ ವ್ಯರ್ಥವಾಗುತ್ತದೆ. ಇದಕ್ಕೆ ಪರ್ಯಾಯವಾಗಿ ಹನಿ ನೀರಾವರಿ ಮತ್ತು ತುಂತುರು ನೀರಾವರಿ ತಂತ್ರಜ್ಞಾನಗಳನ್ನು ಬಳಸುವುದರಿಂದ ನೀರಿನ ಬಳಕೆಯಲ್ಲಿ ಶೇಕಡಾ ೫೦ ರಷ್ಟು ಉಳಿತಾಯವಾಗುತ್ತದೆ.",
                    "ಕೋಲಾರ, ಚಿಕ್ಕಬಳ್ಳಾಪುರ, ತುಮಕೂರು ಮತ್ತು ಬಾಗಲಕೋಟೆ ಜಿಲ್ಲೆಗಳಲ್ಲಿ ಜಲಾನಯನ ಅಭಿವೃದ್ಧಿ ಕಾರ್ಯಕ್ರಮಗಳು ಮಳೆನೀರು ಕೊಯ್ಲು ಮತ್ತು ಕೃಷಿ ಹೊಂಡಗಳ ನಿರ್ಮಾಣಕ್ಕೆ ಹೊಸ ಚೈತನ್ಯ ನೀಡಿವೆ.",
                ],
                "highlights": [
                    "ವ್ಯಾಖ್ಯಾನ — ಸೂಕ್ಷ್ಮ ನೀರಾವರಿ: ಬೆಳೆಗಳ ಬೇರುಗಳಿಗೆ ನೇರವಾಗಿ ಮತ್ತು ನಿಯಂತ್ರಿತ ಪ್ರಮಾಣದಲ್ಲಿ ನೀರು ಮತ್ತು ಪೋಷಕಾಂಶಗಳನ್ನು ತಲುಪಿಸುವ ವೈಜ್ಞಾನಿಕ ನೀರಾವರಿ ವಿಧಾನ.",
                    "ಮುಖ್ಯ ಅಂಶ: ಕೃಷಿ ಹೊಂಡಗಳ ನಿರ್ಮಾಣದಿಂದ ಬರಗಾಲದ ಸಮಯದಲ್ಲೂ ತೋಟಗಾರಿಕೆ ಬೆಳೆಗಳನ್ನು ರಕ್ಷಿಸಲು ಸಾಧ್ಯವಾಗಿದೆ.",
                ],
            },
            {
                "heading": "೨. ಮಣ್ಣಿನ ಫಲವತ್ತತೆ, ಸಾವಯವ ಇಂಗಾಲ ಮತ್ತು ಸಿರಿಧಾನ್ಯಗಳು",
                "paragraphs": [
                    "ದೀರ್ಘಕಾಲದ ರಾಸಾಯನಿಕ ಗೊಬ್ಬರಗಳ ಅತಿಯಾದ ಬಳಕೆಯಿಂದ ಮಣ್ಣಿನ ಸಾವಯವ ಇಂಗಾಲದ ಪ್ರಮಾಣ ಕಡಿಮೆಯಾಗಿದೆ. ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಕಾರ್ಡ್ ಆಧಾರಿತ ಪೋಷಕಾಂಶ ನಿರ್ವಹಣೆ, ಹಸಿರೆಲೆ ಗೊಬ್ಬರ ಮತ್ತು ಎರೆಹುಳು ಗೊಬ್ಬರದ ಬಳಕೆಯು ಮಣ್ಣಿನ ಸೂಕ್ಷ್ಮಜೀವಿಗಳ ಚಟುವಟಿಕೆಯನ್ನು ಪುನರುಜ್ಜೀವನಗೊಳಿಸುತ್ತದೆ.",
                    "ರಾಗಿ, ಜೋಳ, ನವಣೆ, ಸಾಮೆ ಮತ್ತು ಹಾರಕದಂತಹ ಸಿರಿಧಾನ್ಯಗಳು ಕಡಿಮೆ ನೀರಿನಲ್ಲಿ ಮತ್ತು ಕಠಿಣ ಹವಾಮಾನದಲ್ಲೂ ಉತ್ತಮ ಇಳುವರಿ ನೀಡುತ್ತವೆ. ಈ ಬೆಳೆಗಳು ಪೌಷ್ಟಿಕಾಂಶಗಳಿಂದ ಸಮೃದ್ಧವಾಗಿದ್ದು, ಹವಾಮಾನ ವೈಪರೀತ್ಯಗಳನ್ನು ತಡೆದುಕೊಳ್ಳುವ ಶಕ್ತಿಯನ್ನು ಹೊಂದಿವೆ.",
                    "ಬೆಳೆ ಪರಿವರ್ತನೆ ಮತ್ತು ಮಿಶ್ರ ಬೆಳೆ ಪದ್ಧತಿಗಳಿಂದ ಕೀಟಬಾಧೆ ಕಡಿಮೆಯಾಗುವುದಲ್ಲದೆ, ರೈತರಿಗೆ ವರ್ಷವಿಡೀ ನಿರಂತರ ಆದಾಯ ದೊರೆಯುತ್ತದೆ.",
                ],
                "highlights": [
                    "ಪ್ರಮುಖ ಸಂಶೋಧನೆ: ಸಾವಯವ ಗೊಬ್ಬರ ಮತ್ತು ಮಲ್ಚಿಂಗ್ ಬಳಸಿದ ಹೊಲಗಳಲ್ಲಿ ಮಣ್ಣಿನ ತೇವಾಂಶ ಧಾರಣ ಸಾಮರ್ಥ್ಯ ಶೇಕಡಾ ೩೦ ರಷ್ಟು ಹೆಚ್ಚಾಗಿದೆ.",
                    "ಪ್ರಮುಖ ಸಂಶೋಧನೆ: ಸಿರಿಧಾನ್ಯ ಆಧಾರಿತ ಬೆಳೆ ಪದ್ಧತಿಯು ಕೃಷಿ ವೆಚ್ಚವನ್ನು ಶೇಕಡಾ ೨೫ ರಷ್ಟು ಕಡಿಮೆ ಮಾಡುತ್ತದೆ.",
                ],
            },
            {
                "heading": "೩. ಡಿಜಿಟಲ್ ಕೃಷಿ, ರೈತ ಉತ್ಪಾದಕ ಸಂಸ್ಥೆಗಳು ಮತ್ತು ಭವಿಷ್ಯದ ದಿಕ್ಕು",
                "paragraphs": [
                    "ರೈತ ಉತ್ಪಾದಕ ಸಂಸ್ಥೆಗಳು ಸಣ್ಣ ಮತ್ತು ಅತಿ ಸಣ್ಣ ರೈತರಿಗೆ ಗುಣಮಟ್ಟದ ಬೀಜಗಳು, ಯಂತ್ರೋಪಕರಣಗಳ ಬಾಡಿಗೆ ಮತ್ತು ನೇರ ಮಾರುಕಟ್ಟೆ ಸಂಪರ್ಕವನ್ನು ಒದಗಿಸುತ್ತವೆ. ಸಾಮೂಹಿಕ ಮಾರಾಟದಿಂದ ಮಧ್ಯವರ್ತಿಗಳ ಅವಲಂಬನೆ ಕಡಿಮೆಯಾಗಿ ರೈತರಿಗೆ ಉತ್ತಮ ಬೆಲೆ ಸಿಗುತ್ತದೆ.",
                    "ಹವಾಮಾನ ಮುನ್ಸೂಚನೆ, ಉಪಗ್ರಹ ಆಧಾರಿತ ಬೆಳೆ ಮೇಲ್ವಿಚಾರಣೆ ಮತ್ತು ಮಣ್ಣಿನ ತೇವಾಂಶ ಸಂವೇದಕಗಳು ರೈತರಿಗೆ ಸರಿಯಾದ ಸಮಯದಲ್ಲಿ ಬಿತ್ತನೆ ಮತ್ತು ನೀರಾವರಿ ನಿರ್ಧಾರಗಳನ್ನು ತೆಗೆದುಕೊಳ್ಳಲು ಸಹಾಯ ಮಾಡುತ್ತವೆ.",
                    "ಸರ್ಕಾರದ ಸಹಾಯಧನ, ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯಗಳ ಸಂಶೋಧನೆ ಮತ್ತು ಗ್ರಾಮೀಣ ಯುವಕರ ತಂತ್ರಜ್ಞಾನ ಭಾಗವಹಿಸುವಿಕೆಯು ಕರ್ನಾಟಕವನ್ನು ಸುಸ್ಥಿರ ಕೃಷಿಯ ಮಾದರಿ ರಾಜ್ಯವನ್ನಾಗಿ ರೂಪಿಸಲು ನೆರವಾಗುತ್ತದೆ.",
                ],
                "highlights": [
                    "ಶಿಫಾರಸು ೧: ಪ್ರತಿ ಗ್ರಾಮ ಪಂಚಾಯಿತಿಯಲ್ಲಿ ಮಳೆನೀರು ಸಂಗ್ರಹಣೆ ಮತ್ತು ಕೆರೆ ಪುನರುಜ್ಜೀವನಕ್ಕೆ ಆದ್ಯತೆ ನೀಡಬೇಕು.",
                    "ಶಿಫಾರಸು ೨: ರೈತ ಉತ್ಪಾದಕ ಸಂಸ್ಥೆಗಳಿಗೆ ಶೀತಲ ಗೃಹ ಮತ್ತು ಮೌಲ್ಯವರ್ಧನೆ ಘಟಕಗಳ ಸ್ಥಾಪನೆಗೆ ಬೆಂಬಲ ಒದಗಿಸಬೇಕು.",
                ],
            },
        ],
    },
    {
        "language": "Hindi",
        "output": SAMPLES_DIR / "hindi" / "india_digital_public_infrastructure.pdf",
        "title": "भारत में डिजिटल सार्वजनिक अवसंरचना और समावेशी विकास",
        "subtitle": "नीति विश्लेषण रिपोर्ट — डिजिटल पहचान, त्वरित भुगतान और सार्वजनिक सेवा वितरण",
        "pages": [
            {
                "heading": "१. डिजिटल सार्वजनिक अवसंरचना की रूपरेखा",
                "paragraphs": [
                    "भारत की डिजिटल सार्वजनिक अवसंरचना ने नागरिक सेवाओं, वित्तीय समावेशन और शासन की पारदर्शिता में ऐतिहासिक परिवर्तन किया है। खुले मानकों और अंतर-संचालनीय प्रोटोकॉल पर आधारित यह प्रणाली सरकारी और निजी दोनों क्षेत्रों को बड़े पैमाने पर नवाचार करने की सुविधा देती है।",
                    "डिजिटल पहचान प्रणाली, त्वरित भुगतान नेटवर्क और सहमति-आधारित डेटा विनिमय इस ढांचे के तीन मुख्य स्तंभ हैं। इन स्तंभों के समन्वय से दूरदराज के ग्रामीण क्षेत्रों में भी बैंकिंग, छात्रवृत्ति और सामाजिक सुरक्षा लाभ सीधे नागरिकों के खातों में पहुंच रहे हैं।",
                    "कागज-रहित सत्यापन और डिजिटल लॉकर सेवाओं ने प्रमाण-पत्रों के सत्यापन का समय कई दिनों से घटाकर कुछ सेकंड कर दिया है, जिससे प्रशासनिक लागत में उल्लेखनीय कमी आई है।",
                ],
                "highlights": [
                    "परिभाषा — डिजिटल सार्वजनिक अवसंरचना (DPI): साझा डिजिटल प्रणालियों का वह खुला आधार जो पहचान, भुगतान और सुरक्षित डेटा विनिमय के माध्यम से समाज के सभी वर्गों को सेवाएं प्रदान करता है।",
                    "मुख्य निष्कर्ष: प्रत्यक्ष लाभ अंतरण प्रणाली ने कल्याणकारी योजनाओं में रिसाव को कम करके पारदर्शिता बढ़ाई है।",
                ],
            },
            {
                "heading": "२. वित्तीय समावेशन और छोटे व्यवसायों का सशक्तिकरण",
                "paragraphs": [
                    "त्वरित मोबाइल भुगतान नेटवर्क ने छोटे दुकानदारों, स्ट्रीट वेंडरों और महिला स्वयं सहायता समूहों को औपचारिक डिजिटल अर्थव्यवस्था से जोड़ा है। क्यूआर कोड आधारित लेनदेन से नकदी प्रबंधन की चुनौतियां कम हुई हैं और व्यवसायियों का सत्यापित लेनदेन इतिहास तैयार हुआ है।",
                    "सत्यापित डिजिटल नकदी प्रवाह के आधार पर सूक्ष्म और लघु उद्यमों को कम ब्याज पर औपचारिक ऋण प्राप्त करना आसान हो गया है। इससे ग्रामीण और अर्ध-शहरी क्षेत्रों में स्थानीय रोजगार और उद्यमिता को बढ़ावा मिला है।",
                    "ओपन नेटवर्क कॉमर्स प्रोटोकॉल छोटे विक्रेताओं को बिना किसी एकल प्लेटफॉर्म पर निर्भर हुए देशभर के ग्राहकों तक पहुंचने का समान अवसर प्रदान करता है।",
                ],
                "highlights": [
                    "मुख्य निष्कर्ष: छोटे व्यापारियों द्वारा डिजिटल भुगतान अपनाने से औपचारिक ऋण पहुंच में 35 प्रतिशत से अधिक की वृद्धि दर्ज की गई है।",
                    "मुख्य निष्कर्ष: बहुभाषी वॉयस इंटरफेस ने पहली बार डिजिटल सेवाएं उपयोग करने वाले नागरिकों की भागीदारी बढ़ाई है।",
                ],
            },
            {
                "heading": "३. डेटा गोपनीयता, साइबर सुरक्षा और भावी रणनीति",
                "paragraphs": [
                    "डिजिटल सेवाओं के विस्तार के साथ नागरिक डेटा की गोपनीयता और साइबर सुरक्षा सुनिश्चित करना सर्वोच्च प्राथमिकता है। डेटा न्यूनतमकरण, स्पष्ट उपयोगकर्ता सहमति और एंड-टू-एंड एन्क्रिप्शन किसी भी विश्वसनीय डिजिटल प्रणाली के अनिवार्य सिद्धांत हैं।",
                    "स्वास्थ्य और शिक्षा क्षेत्रों में डिजिटल स्वास्थ्य पहचान और डिजिटल शिक्षण संसाधनों के एकीकरण से सेवाओं की गुणवत्ता और निरंतरता में सुधार हो रहा है। ऑफलाइन-सक्षम सेवा केंद्र उन नागरिकों की सहायता करते हैं जिनके पास स्थिर इंटरनेट उपलब्ध नहीं है।",
                    "आने वाले वर्षों में क्षेत्रीय भाषाओं में सुलभ इंटरफेस, डिजिटल साक्षरता अभियान और मजबूत शिकायत निवारण तंत्र भारत की डिजिटल सार्वजनिक अवसंरचना को और अधिक समावेशी तथा सुरक्षित बनाएंगे।",
                ],
                "highlights": [
                    "सुझाव १: सभी सार्वजनिक डिजिटल सेवाओं में स्थानीय भाषा समर्थन और सुगम्यता मानकों को अनिवार्य किया जाए।",
                    "सुझाव २: नियमित साइबर सुरक्षा ऑडिट और नागरिक जागरूकता कार्यक्रमों से डिजिटल विश्वास को सुदृढ़ किया जाए।",
                ],
            },
        ],
    },
    {
        "language": "Tamil",
        "output": SAMPLES_DIR / "tamil" / "tamilnadu_renewable_coastal_conservation.pdf",
        "title": "தமிழ்நாட்டின் புதுப்பிக்கத்தக்க ஆற்றல் மற்றும் கடலோர பாதுகாப்பு",
        "subtitle": "சுற்றுச்சூழல் ஆய்வு அறிக்கை — காற்றாலை, சூரிய மின்சக்தி மற்றும் அலையாத்திக் காடுகள்",
        "pages": [
            {
                "heading": "1. தமிழ்நாட்டின் பசுமை ஆற்றல் முன்னேற்றம்",
                "paragraphs": [
                    "தமிழ்நாடு இந்தியாவின் புதுப்பிக்கத்தக்க ஆற்றல் உற்பத்தியில் முன்னணி மாநிலமாகத் திகழ்கிறது. முப்பந்தல், ஆரல்வாய்மொழி மற்றும் பல்லடம் போன்ற பகுதிகளில் அமைந்துள்ள காற்றாலை மின் நிலையங்கள் மாநிலத்தின் மொத்த மின் தேவையில் பெரும் பங்கை நிறைவு செய்கின்றன.",
                    "சூரிய மின்சக்தி பூங்காக்கள் மற்றும் கூரை சூரிய மின் தகடுகள் தொழில் நிறுவனங்கள் மற்றும் விவசாய பம்புகளுக்கு நம்பகமான பசுமை மின்சாரத்தை வழங்குகின்றன. காற்றாலை மற்றும் சூரிய மின்சக்தியை இணைக்கும் கலப்பின மின் கட்டமைப்புகள் மின் உற்பத்தியின் ஏற்ற இறக்கங்களைக் குறைக்கின்றன.",
                    "மின்கலன் சேமிப்பு நிலையங்கள் மற்றும் நவீன மின்கட்டமைப்பு கட்டுப்பாட்டு மையங்கள் உபரி பசுமை மின்சாரத்தை உச்ச நேரத் தேவைக்குப் பயன்படுத்த உதவுகின்றன.",
                ],
                "highlights": [
                    "வரையறை — கலப்பின புதுப்பிக்கத்தக்க ஆற்றல்: காற்றாலை மற்றும் சூரிய மின்சக்தி அமைப்புகளை ஒரே மின்கட்டமைப்பில் இணைத்து சீரான மின்சாரம் வழங்கும் தொழில்நுட்பம்.",
                    "முக்கியக் கண்டறிதல்: காற்று-சூரிய கலப்பினத் திட்டங்கள் துணை மின்நிலையப் பயன்பாட்டுத் திறனை 32 சதவீதம் உயர்த்துகின்றன.",
                ],
            },
            {
                "heading": "2. கடலோர சுற்றுச்சூழல் மற்றும் அலையாத்திக் காடுகளின் பங்கு",
                "paragraphs": [
                    "தமிழ்நாடு 1,076 கிலோமீட்டர் நீளமுள்ள வளமான கடற்கரையைக் கொண்டுள்ளது. பிச்சாவரம், முத்துப்பேட்டை மற்றும் மன்னார் வளைகுடா பகுதிகளில் உள்ள அலையாத்திக் காடுகள் மற்றும் பவளப்பாறைகள் கடல் அரிப்பு மற்றும் புயல் அலைகளிலிருந்து கடலோர கிராமங்களைப் பாதுகாக்கும் இயற்கை அரண்களாக செயல்படுகின்றன.",
                    "அலையாத்தி மரங்கள் சாதாரண நிலக் காடுகளை விட பல மடங்கு அதிக கார்பனை மண்ணில் சேமித்து வைக்கும் திறன் கொண்டவை. மேலும் அவை மீன்கள், இறால்கள் மற்றும் நண்டுகளின் இனப்பெருக்கத் தளமாக இருந்து மீனவர் வாழ்வாதாரத்தை வலுப்படுத்துகின்றன.",
                    "உள்ளூர் மீனவ சமூகங்கள் மற்றும் வனத்துறையின் கூட்டு முயற்சியால் மேற்கொள்ளப்படும் அலையாத்தி மறுநடவுத் திட்டங்கள் கடலோர உயிரியல் பன்முகத்தன்மையை மீட்டெடுத்து வருகின்றன.",
                ],
                "highlights": [
                    "முக்கியக் கண்டறிதல்: அடர்த்தியான அலையாத்திக் காடுகள் புயல் அலைகளின் வேகத்தை 50 சதவீதம் வரை குறைக்கின்றன.",
                    "முக்கியக் கண்டறிதல்: கடல்நீர் உப்புநீக்கும் ஆலைகளில் சூரிய மின்சக்தியைப் பயன்படுத்துவது கார்பன் உமிழ்வைக் கணிசமாகக் குறைக்கிறது.",
                ],
            },
            {
                "heading": "3. கடல்சார் காற்றாலை மற்றும் காலநிலைத் திட்டமிடல்",
                "paragraphs": [
                    "மன்னார் வளைகுடா மற்றும் கன்னியாகுமரி கடற்பகுதிகளில் கடல்சார் காற்றாலை மின் நிலையங்கள் அமைப்பதற்கான ஆய்வுகள் வேகமாக நடைபெற்று வருகின்றன. கடல் காற்றின் சீரான வேகம் ஆண்டு முழுவதும் அதிக மின் உற்பத்தியை உறுதி செய்கிறது.",
                    "கடலோரத் திட்டமிடலில் சுற்றுச்சூழல் தாக்க மதிப்பீடு, மீன்பிடிப் பாதை பாதுகாப்பு மற்றும் கடல் உயிரினங்களின் இடப்பெயர்வு ஆய்வுகள் கட்டாயமாக இணைக்கப்பட வேண்டும். அறிவியல் தரவுகளின் அடிப்படையிலான கடலோர மண்டல மேலாண்மை வளர்ச்சிக்கும் இயற்கைப் பாதுகாப்புக்கும் சமநிலையை உருவாக்குகிறது.",
                    "பசுமைத் திறன் பயிற்சி, பல்கலைக்கழக ஆராய்ச்சி மற்றும் உள்ளாட்சி அமைப்புகளின் பங்கேற்பு மூலம் தமிழ்நாடு காலநிலை-எதிர்ப்பு கொண்ட பசுமைப் பொருளாதாரத்தை உருவாக்கி வருகிறது.",
                ],
                "highlights": [
                    "பரிந்துரை 1: அனைத்து கடலோர மாவட்டங்களிலும் அலையாத்தி மற்றும் மணற்குன்று பாதுகாப்புத் திட்டங்களை விரிவுபடுத்த வேண்டும்.",
                    "பரிந்துரை 2: பசுமை ஆற்றல் சேமிப்பு மற்றும் மின்கட்டமைப்பு நவீனமயமாக்கலில் முதலீட்டை அதிகரிக்க வேண்டும்.",
                ],
            },
        ],
    },
    {
        "language": "Telugu",
        "output": SAMPLES_DIR / "telugu" / "telugu_rural_telemedicine_healthcare.pdf",
        "title": "తెలుగు రాష్ట్రాలలో ఆధునిక ఆరోగ్య సంరక్షణ మరియు టెలిమెడిసిన్",
        "subtitle": "ఆరోగ్య విధాన నివేదిక — గ్రామీణ టెలిమెడిసిన్, డిజిటల్ ఆరోగ్య రికార్డులు మరియు ముందస్తు నిర్ధారణ",
        "pages": [
            {
                "heading": "1. గ్రామీణ ఆరోగ్య సేవలలో టెలిమెడిసిన్ ప్రాముఖ్యత",
                "paragraphs": [
                    "ఆంధ్రప్రదేశ్ మరియు తెలంగాణ రాష్ట్రాలలో గ్రామీణ మరియు గిరిజన ప్రాంతాలకు నాణ్యమైన వైద్య సేవలను అందించడంలో టెలిమెడిసిన్ కీలక పాత్ర పోషిస్తోంది. ప్రాథమిక ఆరోగ్య కేంద్రాలను జిల్లా ఆసుపత్రులు మరియు బోధనా ఆసుపత్రులలోని నిపుణులైన వైద్యులతో వీడియో సంప్రదింపుల ద్వారా అనుసంధానించడం వల్ల రోగులకు ప్రయాణ వ్యయం మరియు సమయం ఆదా అవుతున్నాయి.",
                    "మధుమేహం, రక్తపోటు మరియు గుండె సంబంధిత దీర్ఘకాలిక వ్యాధులకు నిరంతర పర్యవేక్షణ అవసరం. టెలిమెడిసిన్ కేంద్రాలలో డిజిటల్ స్టెతస్కోప్, పోర్టబుల్ ఈసీజీ మరియు రక్త పరీక్ష పరికరాల సహాయంతో ఆరోగ్య కార్యకర్తలు రోగుల వివరాలను తక్షణమే వైద్యులకు పంపగలుగుతున్నారు.",
                    "సకాలంలో వైద్య సలహా అందడం వల్ల అత్యవసర ఆసుపత్రి చేరికలు తగ్గి, గ్రామీణ కుటుంబాల వైద్య ఖర్చు గణనీయంగా తగ్గుతోంది.",
                ],
                "highlights": [
                    "నిర్వచనం — టెలిమెడిసిన్: సమాచార మరియు కమ్యూనికేషన్ సాంకేతికతను ఉపయోగించి దూర ప్రాంతాలలో ఉన్న రోగులకు వైద్య నిర్ధారణ, చికిత్స సలహా మరియు పర్యవేక్షణ అందించే విధానం.",
                    "ముఖ్య అంశం: గ్రామీణ టెలి-సంప్రదింపుల వల్ల రోగుల సగటు ప్రయాణ దూరం 40 కిలోమీటర్ల కంటే ఎక్కువ తగ్గింది.",
                ],
            },
            {
                "heading": "2. ఎలక్ట్రానిక్ ఆరోగ్య రికార్డులు మరియు మాతాశిశు సంరక్షణ",
                "paragraphs": [
                    "డిజిటల్ ఆరోగ్య రికార్డులు రోగి యొక్క వ్యాధి చరిత్ర, మందుల వివరాలు మరియు ప్రయోగశాల ఫలితాలను సురక్షితంగా ఒకే చోట నిల్వ చేస్తాయి. దీనివల్ల రోగి ఏ ఆసుపత్రికి వెళ్ళినా పునరావృత పరీక్షల అవసరం తగ్గి ఖచ్చితమైన చికిత్స అందుతుంది.",
                    "గర్భిణీ స్త్రీలు మరియు నవజాత శిశువుల ఆరోగ్య పర్యవేక్షణలో మొబైల్ ఆధారిత రిమైండర్లు, టీకా షెడ్యూల్ ట్రాకింగ్ మరియు పోషకాహార మార్గదర్శకత్వం అద్భుతమైన ఫలితాలను ఇస్తున్నాయి. అధిక ప్రమాదం ఉన్న గర్భాలను ముందుగానే గుర్తించి ప్రత్యేక వైద్య సంరక్షణ అందించడం సాధ్యమవుతోంది.",
                    "ఆశా కార్యకర్తలు మరియు నర్సులకు తెలుగు భాషలో సులభమైన డిజిటల్ శిక్షణ మాడ్యూల్స్ అందించడం వల్ల క్షేత్రస్థాయి సేవల నాణ్యత మెరుగుపడింది.",
                ],
                "highlights": [
                    "ముఖ్య ఫలితం: డిజిటల్ మాతాశిశు ట్రాకింగ్ అమలు చేసిన మండలాలలో సంస్థాగత ప్రసవాలు మరియు టీకా కవరేజ్ గణనీయంగా పెరిగాయి.",
                    "ముఖ్య ఫలితం: ముందస్తు స్క్రీనింగ్ ద్వారా దీర్ఘకాలిక వ్యాధుల నిర్ధారణ రేటు 38 శాతం పెరిగింది.",
                ],
            },
            {
                "heading": "3. రోగనిర్ధారణ మౌలిక సదుపాయాలు మరియు భవిష్యత్ లక్ష్యాలు",
                "paragraphs": [
                    "హబ్-అండ్-స్పోక్ నమూనాలో ఏర్పాటు చేసిన ఉచిత రోగనిర్ధారణ కేంద్రాలు గ్రామ స్థాయిలో నమూనాలను సేకరించి జిల్లా ప్రయోగశాలలలో పరీక్షించి, డిజిటల్ నివేదికలను త్వరగా అందిస్తున్నాయి. ఈ విధానం గ్రామీణ రోగులకు ఖరీదైన ప్రైవేట్ పరీక్షల భారాన్ని తగ్గించింది.",
                    "బ్రాడ్‌బ్యాండ్ అనుసంధానం, సౌరశక్తి బ్యాకప్ మరియు రోగి డేటా గోప్యతా ప్రమాణాలు టెలిమెడిసిన్ వ్యవస్థ యొక్క దీర్ఘకాలిక స్థిరత్వానికి అవసరం. ప్రతి ఆరోగ్య కేంద్రంలో నమ్మకమైన ఇంటర్నెట్ మరియు మందుల సరఫరా గొలుసును బలోపేతం చేయడం ముఖ్యం.",
                    "వైద్య విద్య, ప్రజా ఆరోగ్య పరిశోధన మరియు స్థానిక భాషా సాంకేతికతల సమన్వయంతో తెలుగు రాష్ట్రాలు అందరికీ అందుబాటులో ఉండే ఆధునిక ఆరోగ్య సంరక్షణ నమూనాను నిర్మించగలవు.",
                ],
                "highlights": [
                    "సిఫార్సు 1: అన్ని ప్రాథమిక ఆరోగ్య కేంద్రాలలో నిరంతర విద్యుత్ మరియు హై-స్పీడ్ ఇంటర్నెట్ సదుపాయాన్ని నిర్ధారించాలి.",
                    "సిఫార్సు 2: రోగి సమాచార భద్రత కోసం స్పష్టమైన గోప్యతా నిబంధనలు మరియు తెలుగు భాషా ఇంటర్‌ఫేస్‌లను విస్తరించాలి.",
                ],
            },
        ],
    },
]


def _register_font_pair(language: str) -> tuple[str, str]:
    reg_path = resolve_font_path(language, bold=False)
    bold_path = resolve_font_path(language, bold=True)
    if not reg_path:
        raise FileNotFoundError(f"Unicode font missing for {language}")

    reg_name = f"Noto_{language}_Reg"
    bold_name = f"Noto_{language}_Bold"
    registered = set(pdfmetrics.getRegisteredFontNames())
    if reg_name not in registered:
        pdfmetrics.registerFont(TTFont(reg_name, str(reg_path)))
    if bold_path and bold_name not in registered:
        pdfmetrics.registerFont(TTFont(bold_name, str(bold_path)))
    elif not bold_path:
        bold_name = reg_name
    return reg_name, bold_name


def generate_all_samples(force: bool = True) -> List[Path]:
    """Generate all 5 multilingual sample PDFs and verify Unicode extraction."""
    generated: List[Path] = []
    signal_red = colors.HexColor("#E10600")
    charcoal = colors.HexColor("#2A2A2A")
    dark_charcoal = colors.HexColor("#1F1F1F")
    muted = colors.HexColor("#555555")
    light_bg = colors.HexColor("#F5F5F5")
    border_silver = colors.HexColor("#D4D4D4")

    for item in SAMPLE_CONTENT:
        language = item["language"]
        out_path: Path = item["output"]
        if out_path.exists() and not force:
            generated.append(out_path)
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        font_reg, font_bold = _register_font_pair(language)
        latin_reg, latin_bold = _register_font_pair("English")

        def _fmt_text(txt: str) -> str:
            if language == "English":
                return html.escape(txt)
            import re as _re
            parts = _re.split(r"([A-Za-z0-9\(\)\-]+(?:\s+[A-Za-z0-9\(\)\-]+)*)", txt)
            out_chunks = []
            for pt in parts:
                if not pt:
                    continue
                esc = html.escape(pt)
                if _re.search(r"[A-Za-z]", pt):
                    out_chunks.append(f'<font name="{latin_reg}">{esc}</font>')
                else:
                    out_chunks.append(esc)
            return "".join(out_chunks)

        title_style = ParagraphStyle(
            "DocTitle",
            fontName=font_bold,
            fontSize=17,
            leading=24,
            textColor=dark_charcoal,
            spaceAfter=6,
        )
        subtitle_style = ParagraphStyle(
            "DocSubtitle",
            fontName=font_reg,
            fontSize=10,
            leading=15,
            textColor=muted,
            spaceAfter=10,
        )
        heading_style = ParagraphStyle(
            "SectionHeading",
            fontName=font_bold,
            fontSize=12.5,
            leading=19,
            textColor=charcoal,
            spaceBefore=6,
            spaceAfter=10,
        )
        body_style = ParagraphStyle(
            "BodyText",
            fontName=font_reg,
            fontSize=10.8,
            leading=18,
            textColor=dark_charcoal,
            spaceAfter=10,
        )
        box_title_style = ParagraphStyle(
            "BoxTitle",
            fontName=latin_bold,
            fontSize=9.8,
            leading=14,
            textColor=signal_red,
            spaceAfter=4,
        )
        box_item_style = ParagraphStyle(
            "BoxItem",
            fontName=font_reg,
            fontSize=9.8,
            leading=15.5,
            textColor=charcoal,
            leftIndent=8,
            spaceAfter=4,
        )

        story = []
        total_pages = len(item["pages"])
        for idx, page_data in enumerate(item["pages"], start=1):
            if idx == 1:
                story.append(Paragraph(_fmt_text(item["title"]), title_style))
                story.append(Paragraph(_fmt_text(item["subtitle"]), subtitle_style))
                story.append(HRFlowable(width="100%", thickness=1.5, color=signal_red, spaceAfter=14))

            story.append(Paragraph(_fmt_text(page_data["heading"]), heading_style))
            for para in page_data["paragraphs"]:
                story.append(Paragraph(_fmt_text(para), body_style))

            story.append(Spacer(1, 6))
            box_flowables = [Paragraph("Key Notes &amp; Reference Points", box_title_style)]
            for h in page_data["highlights"]:
                box_flowables.append(Paragraph(f"• {_fmt_text(h)}", box_item_style))

            callout = Table([[box_flowables]], colWidths=[168 * mm])
            callout.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), light_bg),
                        ("BOX", (0, 0), (-1, -1), 0.6, border_silver),
                        ("LINEBEFORE", (0, 0), (0, -1), 3, signal_red),
                        ("TOPPADDING", (0, 0), (-1, -1), 8),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ]
                )
            )
            story.append(callout)

            if idx < total_pages:
                story.append(PageBreak())

        def _draw_footer(canvas, doc_obj):
            canvas.saveState()
            canvas.setStrokeColor(border_silver)
            canvas.line(20 * mm, 16 * mm, A4[0] - 20 * mm, 16 * mm)
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(muted)
            canvas.drawString(20 * mm, 11 * mm, f"PDF Auto Summarizer Sample — {language}")
            canvas.drawRightString(A4[0] - 20 * mm, 11 * mm, f"Page {doc_obj.page} of {total_pages}")
            canvas.restoreState()

        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=A4,
            leftMargin=20 * mm,
            rightMargin=20 * mm,
            topMargin=20 * mm,
            bottomMargin=22 * mm,
            title=item["title"],
            author="PDF Auto Summarizer",
        )
        doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)

        # Verify clean Unicode text extraction with PyMuPDF
        with fitz.open(str(out_path)) as verify_doc:
            assert verify_doc.page_count == total_pages, f"Expected {total_pages} pages for {language}, got {verify_doc.page_count}"
            extracted = "\n".join(p.get_text("text") for p in verify_doc)
            assert item["title"][:12] in extracted, f"Unicode title mismatch for {language}"
            assert len(extracted.strip()) > 600, f"Extracted text too short for {language}"

        generated.append(out_path)
    return generated


if __name__ == "__main__":
    paths = generate_all_samples(force=True)
    for p in paths:
        with fitz.open(str(p)) as d:
            lines = [ln.strip() for ln in d[0].get_text("text").splitlines() if ln.strip()][:2]
            print(f"[OK] {p.relative_to(APP_ROOT)} | pages={d.page_count} | size={p.stat().st_size}B | head={lines}")
