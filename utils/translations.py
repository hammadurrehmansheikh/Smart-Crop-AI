"""Bilingual English and Urdu UI translation catalog."""

from __future__ import annotations

from typing import Dict

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "app_title": {"en": "Smart Crop AI", "ur": "اسمارٹ کراپ اے آئی"},
    "tagline": {
        "en": "Intelligent Crop Health Monitoring & Disease Detection",
        "ur": "ذہین فصل صحت کی نگرانی اور بیماریوں کی تشخیص",
    },
    "navigation": {"en": "Navigation", "ur": "مینیو"},
    "language": {"en": "Language", "ur": "زبان"},
    "system_status": {"en": "System Status", "ur": "سسٹم کی صورتحال"},
    "ai_model": {"en": "AI Model", "ur": "اے آئی ماڈل"},
    "database": {"en": "Database", "ur": "ڈیٹا بیس"},
    "ready": {"en": "Ready", "ur": "تیار"},
    "not_trained": {"en": "Not Trained", "ur": "تربیت درکار"},
    "connected": {"en": "Connected", "ur": "منسلک"},
    "disconnected": {"en": "Disconnected", "ur": "منقطع"},
    # Page names
    "nav_dashboard": {"en": "Home Dashboard", "ur": "ہوم ڈیش بورڈ"},
    "nav_detection": {"en": "AI Disease Detection", "ur": "اے آئی بیماری کی تشخیص"},
    "nav_crops": {"en": "Supported Crops", "ur": "معاون فصلیں"},
    "nav_disease_center": {"en": "Disease Info Center", "ur": "بیماریوں کی معلومات"},
    "nav_history": {"en": "Scan History", "ur": "اسکین ہسٹری"},
    "nav_profile": {"en": "Farmer Profile", "ur": "کسان پروفائل"},
    "nav_settings": {"en": "Settings", "ur": "ترتیبات"},
    # Dashboard
    "dashboard_title": {"en": "Crop Health Analytics Dashboard", "ur": "فصلوں کی صحت کا تجزیاتی ڈیش بورڈ"},
    "dashboard_subtitle": {
        "en": "Real-time overview of leaf diagnostics, disease prevalence, and field scan activity.",
        "ur": "پتوں کی تشخیص، بیماریوں کے پھیلاؤ اور کھیت کے معائنے کی تازہ ترین تفصیلات۔",
    },
    "total_scans": {"en": "Total Scans", "ur": "کل اسکین"},
    "healthy_plants": {"en": "Healthy Plants", "ur": "صحت مند پودے"},
    "infected_plants": {"en": "Infected Plants", "ur": "متاثرہ پودے"},
    "healthy_rate": {"en": "Healthy Rate", "ur": "صحت کی شرح"},
    "health_distribution": {"en": "Plant Health Distribution", "ur": "پودوں کی صحت کی تقسیم"},
    "top_diseases": {"en": "Most Frequently Detected Diseases", "ur": "سب سے زیادہ پائی جانے والی بیماریاں"},
    "scans_by_crop": {"en": "Scans by Crop", "ur": "فصل کے لحاظ سے اسکین"},
    "scan_trend": {"en": "Scan Activity Over Time", "ur": "وقت کے ساتھ اسکین کی سرگرمی"},
    "recent_scans": {"en": "Recent Scan History", "ur": "حالیہ اسکین ہسٹری"},
    "no_scans_yet": {
        "en": "No leaf scans have been recorded yet. Visit AI Disease Detection after training the model to start scanning.",
        "ur": "ابھی تک کوئی اسکین ریکارڈ نہیں ہوا۔ ماڈل کی تربیت کے بعد اے آئی بیماری کی تشخیص کے صفحے پر جائیں۔",
    },
    "healthy": {"en": "Healthy", "ur": "صحت مند"},
    "infected": {"en": "Infected", "ur": "متاثرہ"},
    # Detection
    "detection_title": {"en": "AI Leaf Disease Detection", "ur": "اے آئی پتوں کی بیماری کی تشخیص"},
    "detection_subtitle": {
        "en": "Upload a clear leaf photograph (JPG, JPEG, PNG) for MobileNetV2 / CNN inference and treatment guidance.",
        "ur": "تشخیص اور علاج کی رہنمائی کے لیے پتے کی واضح تصویر (JPG، JPEG، PNG) اپ لوڈ کریں۔",
    },
    "model_missing_title": {
        "en": "Trained AI Model Required",
        "ur": "تربیت یافتہ اے آئی ماڈل درکار ہے",
    },
    "model_missing_desc": {
        "en": "No trained Keras model is currently loaded. Smart Crop AI never fabricates predictions. Please prepare the PlantVillage dataset and run the training pipeline first.",
        "ur": "اس وقت کوئی تربیت یافتہ ماڈل موجود نہیں ہے۔ اسمارٹ کراپ اے آئی جعلی نتائج نہیں دکھاتا۔ براہ کرم پہلے ڈیٹاسیٹ تیار کر کے ماڈل کو تربیت دیں۔",
    },
    "select_farmer": {"en": "Select Farmer Profile (Optional)", "ur": "کسان پروفائل منتخب کریں (اختیاری)"},
    "guest_farmer": {"en": "Guest / Anonymous", "ur": "مہمان / نامعلوم"},
    "upload_prompt": {"en": "Upload Crop Leaf Image", "ur": "فصل کے پتے کی تصویر اپ لوڈ کریں"},
    "analyze_btn": {"en": "Analyze Leaf Image", "ur": "پتے کا تجزیہ کریں"},
    "clear_btn": {"en": "Clear / New Scan", "ur": "صاف کریں / نیا اسکین"},
    "predicted_crop": {"en": "Predicted Crop", "ur": "فصل کا نام"},
    "predicted_disease": {"en": "Diagnosis", "ur": "تشخیص"},
    "confidence": {"en": "Confidence", "ur": "اعتماد کا تناسب"},
    "status": {"en": "Health Status", "ur": "صحت کی حالت"},
    "top3_predictions": {"en": "Top 3 Model Predictions", "ur": "ماڈل کی سرفہرست 3 پیش گوئیاں"},
    "treatment_guidance": {"en": "Practical Treatment & Prevention Guidance", "ur": "عملی علاج اور بچاؤ کی رہنمائی"},
    "symptoms": {"en": "Symptoms", "ur": "علامات"},
    "causes": {"en": "Causes", "ur": "وجوہات"},
    "prevention": {"en": "Prevention Methods", "ur": "بچاؤ کے طریقے"},
    "organic_treatment": {"en": "Organic Treatment", "ur": "نامیاتی (قدرتی) علاج"},
    "chemical_treatment": {"en": "Chemical Treatment Guidance", "ur": "کیمیائی علاج کی رہنمائی"},
    "safety_warning_title": {"en": "Agricultural Safety Notice", "ur": "زرعی حفاظتی انتباہ"},
    # Supported crops
    "crops_title": {"en": "Supported Crops & Extensible Architecture", "ur": "معاون فصلیں اور توسیعی نظام"},
    "crops_subtitle": {
        "en": "Initially configured for Tomato, Potato, Wheat, and Cotton with modular support for adding new crops.",
        "ur": "ابتدائی طور پر ٹماٹر، آلو، گندم اور کپاس کے لیے ترتیب دیا گیا ہے اور نئی فصلوں کے اضافے کی مکمل گنجائش ہے۔",
    },
    # Disease center
    "disease_center_title": {"en": "Disease Information Center", "ur": "بیماریوں کی معلوماتی لائبریری"},
    "disease_center_subtitle": {
        "en": "Searchable bilingual agricultural knowledge base with symptoms, prevention, and safe treatment options.",
        "ur": "علامات، بچاؤ اور محفوظ علاج کی معلومات پر مشتمل دو لسانی زرعی ذخیرہ۔",
    },
    "search_diseases": {"en": "Search disease, crop, or symptom...", "ur": "بیماری، فصل یا علامت تلاش کریں..."},
    "filter_crop": {"en": "Filter by Crop", "ur": "فصل کے مطابق فلٹر"},
    "filter_status": {"en": "Filter by Status", "ur": "حالت کے مطابق فلٹر"},
    "all": {"en": "All", "ur": "تمام"},
    "english_explanation": {"en": "English Explanation", "ur": "انگریزی وضاحت"},
    "urdu_explanation": {"en": "Urdu Explanation", "ur": "اردو وضاحت"},
    # History
    "history_title": {"en": "Scan History & Records", "ur": "اسکین ہسٹری اور ریکارڈز"},
    "history_subtitle": {
        "en": "Review previous leaf diagnoses, confidence scores, and manage your saved scan records.",
        "ur": "پچھلی تشخیص، اعتماد کے اسکور دیکھیں اور اپنے محفوظ ریکارڈز کا انتظام کریں۔",
    },
    "delete_record": {"en": "Delete Record", "ur": "ریکارڈ حذف کریں"},
    "scan_id": {"en": "Scan ID", "ur": "اسکین آئی ڈی"},
    "date_time": {"en": "Date & Time", "ur": "تاریخ اور وقت"},
    "farmer": {"en": "Farmer", "ur": "کسان"},
    # Farmer Profile
    "profile_title": {"en": "Farmer Profile Management", "ur": "کسان پروفائل کا انتظام"},
    "profile_subtitle": {
        "en": "Register and manage farmer accounts with validated contact details and privacy-masked shared views.",
        "ur": "تصدیق شدہ رابطے کی معلومات اور پرائیویسی تحفظ کے ساتھ کسان پروفائل بنائیں اور دیکھیں۔",
    },
    "farmer_name": {"en": "Full Name", "ur": "مکمل نام"},
    "contact_info": {"en": "Contact (Phone or Email)", "ur": "رابطہ (فون یا ای میل)"},
    "region": {"en": "Region / District", "ur": "علاقہ / ضلع"},
    "save_profile": {"en": "Save Farmer Profile", "ur": "پروفائل محفوظ کریں"},
    "recent_activity": {"en": "Recent Activity", "ur": "حالیہ سرگرمی"},
    # Settings
    "settings_title": {"en": "System Settings & Diagnostics", "ur": "سسٹم کی ترتیبات اور تشخیصی معلومات"},
    "settings_subtitle": {
        "en": "Manage interface language, inspect AI model readiness, database health, and optional IoT integration.",
        "ur": "زبان منتخب کریں، اے آئی ماڈل کی حالت، ڈیٹا بیس اور اختیاری سینسر ماڈیول کا جائزہ لیں۔",
    },
    "app_info": {"en": "Application Information", "ur": "ایپلی کیشن کی معلومات"},
    "model_status": {"en": "AI Model Status", "ur": "اے آئی ماڈل کی صورتحال"},
    "db_status": {"en": "Database Status", "ur": "ڈیٹا بیس کی صورتحال"},
    "iot_module": {"en": "Optional Future IoT Module", "ur": "اختیاری مستقبل کا آئی او ٹی ماڈیول"},
}


def t(key: str, lang: str = "en") -> str:
    """Lookup a translated UI string with safe English fallback."""
    entry = TRANSLATIONS.get(key)
    if not entry:
        return key
    return entry.get(lang, entry.get("en", key))


def is_rtl(lang: str) -> bool:
    """Return True when Urdu RTL layout is active."""
    return lang == "ur"
