import feedparser
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime, timedelta
from urllib.parse import quote
import re
import json

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np

# Modelli per analisi finanziaria
finbert_model = AutoModelForSequenceClassification.from_pretrained("yiyanghkust/finbert-tone")
finbert_tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")

class StockNewsAnalyzer:
    def __init__(self):
        self.labels = ['Positive', 'Negative', 'Neutral']
        self.analyzer = SentimentIntensityAnalyzer()
        self.stock_keywords = {
            'netflix': ['netflix', 'nflx', 'streaming', 'subscribers'],
            'tech': ['tech', 'technology', 'nasdaq', 'faang'],
            'earnings': ['earnings', 'quarterly', 'revenue', 'profit', 'eps'],
            'streaming': ['streaming', 'disney', 'hbo', 'prime video', 'content'],
            'market': ['stock', 'share', 'trading', 'investment', 'bullish', 'bearish'],
            'growth': ['growth', 'expansion', 'user growth', 'subscriber growth']
        }
        
    def fetch_stock_news(self, query, num_articles=15, hours_back=48):
        """Fetch news per azioni specifiche"""
        rss_url = f"https://news.google.com/rss/search?q={quote(query)}+stock&hl=en-US&gl=US&ceid=US:en"
        feed = feedparser.parse(rss_url)
        
        cutoff_time = datetime.now() - timedelta(hours=hours_back)
        recent_articles = []
        
        for item in feed.entries:
            try:
                if hasattr(item, 'published_parsed') and item.published_parsed:
                    published = datetime(*item.published_parsed[:6])
                    # Correzione date future
                    if published > datetime.now():
                        published = datetime.now()
                else:
                    published = datetime.now()
                    
                if published >= cutoff_time:
                    content = self.fetch_article_content(item.link)
                    
                    if self.is_stock_related(content.lower() + " " + item.title.lower()):
                        recent_articles.append({
                            "title": item.title,
                            "link": item.link,
                            "published": published,
                            "content": content,
                            "source": getattr(item, 'source', {}).get('title', 'Unknown'),
                            "query": query,
                            "stock_category": self.detect_stock_category(item.title + " " + content)
                        })
                        
                    if len(recent_articles) >= num_articles:
                        break
            except:
                continue
                
        return recent_articles

    def is_stock_related(self, text):
        """Verifica se il testo è relativo ad azioni"""
        stock_terms = [
            'stock', 'share', 'trading', 'investment', 'earnings', 'revenue',
            'profit', 'eps', 'dividend', 'bullish', 'bearish', 'analyst',
            'price target', 'upgrade', 'downgrade', 'wall street', 'market'
        ]
        return any(term in text.lower() for term in stock_terms)

    def detect_stock_category(self, text):
        """Rileva la categoria dell'articolo"""
        text_lower = text.lower()
        categories = []
        
        for category, keywords in self.stock_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                categories.append(category)
        
        return categories if categories else ['general']

    def fetch_article_content(self, url):
        """Estrae contenuto articolo"""
        try:
            response = requests.get(url, timeout=10, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            
            for element in soup(['script', 'style', 'nav', 'header', 'footer']):
                element.decompose()
            
            content_selectors = [
                'article',
                '.article-content',
                '.story-content',
                '.post-content',
                '[role="main"]',
                'main'
            ]
            
            content = ""
            for selector in content_selectors:
                elements = soup.select(selector)
                if elements:
                    content = ' '.join([elem.get_text().strip() for elem in elements])
                    break
            
            if not content:
                paragraphs = soup.find_all('p')
                content = ' '.join([p.get_text() for p in paragraphs if len(p.get_text()) > 50])
            
            content = re.sub(r'\s+', ' ', content)
            return content.strip()[:5000]
            
        except requests.RequestException:
            return ""

    def analyze_sentiment_advanced(self, text):
        """Analisi sentiment per azioni"""
        if not text.strip():
            return 0.0, 'Neutral', 0.0
        
        # VADER
        vader_scores = self.analyzer.polarity_scores(text)
        vader_polarity = vader_scores['compound']
        
        # FinBERT per analisi finanziaria
        inputs = finbert_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = finbert_model(**inputs)
        
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1).numpy()[0]
        finbert_index = np.argmax(probabilities)
        finbert_confidence = probabilities[finbert_index]
        
        # TextBlob
        blob = TextBlob(text)
        textblob_polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Sentiment combinato
        combined_score = (vader_polarity * 0.4 + 
                         (1 if finbert_index == 0 else -1 if finbert_index == 1 else 0) * finbert_confidence * 0.4 +
                         textblob_polarity * 0.2)
        
        if combined_score > 0.1:
            sentiment = 'Positive'
        elif combined_score < -0.1:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
            
        return combined_score, sentiment, subjectivity

    def extract_stock_phrases(self, text):
        """Estrae frasi specifiche per azioni"""
        try:
            clean_text = re.sub(r'[^\w\s]', ' ', text)
            clean_text = re.sub(r'\s+', ' ', clean_text)
            
            blob = TextBlob(clean_text)
            words = [word for word in blob.words if len(word) > 3 and word.isalpha()]
            
            stock_stopwords = [
                'this', 'that', 'with', 'from', 'have', 'has', 'what', 'when',
                'which', 'will', 'would', 'about', 'after', 'during', 'while'
            ]
            filtered_words = [word for word in words if word.lower() not in stock_stopwords]
            
            unique_words = list(set(filtered_words))
            unique_words.sort(key=len, reverse=True)
            
            return unique_words[:5]
            
        except:
            words = text.split()
            important = [w for w in words if len(w) > 4 and w.isalpha()]
            return list(set(important))[:5]

    def analyze_stock_urgency(self, article):
        """Analizza urgenza per trading azionario"""
        title_lower = article['title'].lower()
        content_lower = article['content'].lower()
        
        stock_urgency_keywords = {
            'earnings': ['earnings', 'quarterly results', 'revenue', 'eps', 'profit'],
            'analyst': ['analyst', 'upgrade', 'downgrade', 'price target', 'rating'],
            'market_move': ['surge', 'plunge', 'rally', 'crash', 'jump', 'drop'],
            'breaking': ['breaking', 'urgent', 'alert', 'just in'],
            'guidance': ['guidance', 'forecast', 'outlook', 'prediction'],
            'merger': ['merger', 'acquisition', 'takeover', 'deal']
        }
        
        urgency_score = 0
        urgency_factors = []
        
        for category, keywords in stock_urgency_keywords.items():
            count = sum(1 for keyword in keywords if keyword in title_lower or keyword in content_lower)
            if count > 0:
                urgency_factors.append(category)
                urgency_score += count * 2
        
        return urgency_score, urgency_factors

    def generate_stock_48h_forecast(self, articles):
        """Genera previsioni per azioni nelle prossime 48 ore"""
        if not articles:
            return "Nessun dato sufficiente per generare previsioni"
        
        total_sentiment_score = 0
        total_urgency = 0
        stock_categories = {}
        key_events = []
        
        for article in articles:
            sentiment_score, sentiment, subjectivity = self.analyze_sentiment_advanced(
                article['title'] + " " + article['content']
            )
            urgency_score, urgency_factors = self.analyze_stock_urgency(article)
            stock_phrases = self.extract_stock_phrases(article['content'])
            
            total_sentiment_score += sentiment_score
            total_urgency += urgency_score
            
            for category in article['stock_category']:
                stock_categories[category] = stock_categories.get(category, 0) + 1
            
            if urgency_score > 3 or abs(sentiment_score) > 0.4:
                key_events.append({
                    'title': article['title'],
                    'sentiment': sentiment,
                    'sentiment_score': sentiment_score,
                    'urgency_factors': urgency_factors,
                    'stock_phrases': stock_phrases,
                    'categories': article['stock_category'],
                    'source': article['source'],
                    'published': article['published']
                })
        
        avg_sentiment = total_sentiment_score / len(articles)
        avg_urgency = total_urgency / len(articles)
        
        recommendations = self.generate_stock_recommendations(avg_sentiment, avg_urgency, stock_categories)
        
        return {
            'overall_sentiment': 'Positive' if avg_sentiment > 0.1 else 'Negative' if avg_sentiment < -0.1 else 'Neutral',
            'sentiment_score': avg_sentiment,
            'urgency_level': avg_urgency,
            'stock_categories': dict(sorted(stock_categories.items(), key=lambda x: x[1], reverse=True)[:5]),
            'key_events': key_events[:5],
            'recommendations': recommendations,
            'articles_analyzed': len(articles),
            'analysis_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    def generate_stock_recommendations(self, sentiment, urgency, categories):
        """Genera raccomandazioni per trading azionario"""
        recommendations = []
        
        # Raccomandazioni basate su sentiment
        if sentiment > 0.3 and urgency > 2.5:
            recommendations.append("🚀 **TREND BULLISH FORTE** - Considera entry long")
        elif sentiment > 0.2:
            recommendations.append("📈 **SENTIMENT POSITIVO** - Buono per accumulo")
        elif sentiment < -0.3 and urgency > 2.5:
            recommendations.append("🔻 **TREND BEARISH FORTE** - Considera short o uscite")
        elif sentiment < -0.2:
            recommendations.append("📉 **SENTIMENT NEGATIVO** - Riduci esposizione")
        else:
            recommendations.append("⚖️ **MERCATO STABILE** - Strategia conservativa")
        
        # Raccomandazioni basate su urgenza
        if urgency > 3:
            recommendations.append("🎯 **ALTA VOLATILITÀ ATTESA** - Prepra liquidità")
        elif urgency > 2:
            recommendations.append("📊 **AUMENTO ATTIVITÀ** - Monitora da vicino")
        
        # Raccomandazioni basate su categorie
        top_category = max(categories.items(), key=lambda x: x[1])[0] if categories else None
        
        if top_category == 'earnings':
            recommendations.append("💰 **FOCUS EARNINGS** - Attenzione a risultati trimestrali")
        elif top_category == 'netflix':
            recommendations.append("🎬 **NETFLIX SPECIFICO** - Monitora subscriber growth")
        elif top_category == 'analyst':
            recommendations.append("📋 **ANALYST ACTION** - Valuta upgrade/downgrade")
        
        return recommendations

    def create_stock_executive_summary(self, forecast):
        """Crea report esecutivo per azioni"""
        summary = f"""
📊 STOCK MARKET REPORT - PROSSIME 48 ORE 📊
Data analisi: {forecast['analysis_time']}
Articoli analizzati: {forecast['articles_analyzed']}

📈 SENTIMENT OVERALL: {forecast['overall_sentiment']} (score: {forecast['sentiment_score']:.2f})
🚨 LIVELLO URGENZA: {forecast['urgency_level']:.1f}/5

🏷️ CATEGORIE PRINCIPALI:
"""
        for category, count in forecast['stock_categories'].items():
            percentage = (count / forecast['articles_analyzed']) * 100
            summary += f"• {category.title()}: {count} articoli ({percentage:.1f}%)\n"
        
        summary += "\n🎯 RACCOMANDAZIONI TRADING:\n"
        for rec in forecast['recommendations']:
            summary += f"• {rec}\n"
        
        if forecast['key_events']:
            summary += "\n📈 EVENTI CHIAVE DA MONITORARE:\n"
            for event in forecast['key_events']:
                sentiment_icon = "🟢" if event['sentiment'] == 'Positive' else "🔴" if event['sentiment'] == 'Negative' else "🟡"
                summary += f"{sentiment_icon} {event['title'][:70]}...\n"
                summary += f"   📍 Categorie: {', '.join(event['categories'][:3])}\n"
                if event['stock_phrases']:
                    summary += f"   🔍 Key phrases: {', '.join(event['stock_phrases'][:2])}\n"
        
        return summary

def main():
    analyzer = StockNewsAnalyzer()
    
    # Query specifiche per Netflix e tech stocks
    stock_queries = [
        "Netflix NFLX stock",
        "Netflix earnings", 
        "Netflix subscriber growth",
        "streaming wars",
        "tech stocks market",
        "FAANG stocks",
        "Netflix price target",
        "streaming competition"
    ]
    
    print("🔍 Raccolta e analisi news Netflix in corso...")
    all_articles = []
    
    for query in stock_queries:
        print(f"📰 Cercando: {query}")
        articles = analyzer.fetch_stock_news(query, num_articles=8, hours_back=48)
        all_articles.extend(articles)
        print(f"   Trovati {len(articles)} articoli recenti")
    
    print(f"\n📊 Totale articoli da analizzare: {len(all_articles)}")
    
    if not all_articles:
        print("❌ Nessun articolo recente trovato")
        return
    
    # Analisi avanzata
    print("\n🧠 Analisi sentiment e urgenza Netflix...")
    forecast = analyzer.generate_stock_48h_forecast(all_articles)
    
    # Report esecutivo
    print("\n" + "="*80)
    print(analyzer.create_stock_executive_summary(forecast))
    print("="*80)
    
    # Salva report dettagliato
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    with open(f"netflix_stock_report_{timestamp}.json", 'w') as f:
        json.dump(forecast, f, indent=2, default=str)
    
    print(f"\n💾 Report Netflix dettagliato salvato come: netflix_stock_report_{timestamp}.json")

if __name__ == "__main__":
    main()