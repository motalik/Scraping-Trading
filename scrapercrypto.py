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

# Modelli per analisi crypto
finbert_model = AutoModelForSequenceClassification.from_pretrained("yiyanghkust/finbert-tone")
finbert_tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")

class CryptoNewsAnalyzer:
    def __init__(self):
        self.labels = ['Positive', 'Negative', 'Neutral']
        self.analyzer = SentimentIntensityAnalyzer()
        self.crypto_keywords = {
            'bitcoin': ['bitcoin', 'btc', 'satoshi'],
            'ethereum': ['ethereum', 'eth', 'vitalik'],
            'defi': ['defi', 'decentralized finance', 'yield farming', 'liquidity pool'],
            'nft': ['nft', 'non-fungible token', 'digital art'],
            'regulation': ['regulation', 'sec', 'regulation', 'legal', 'law'],
            'technology': ['blockchain', 'smart contract', 'dapp', 'layer 2'],
            'market': ['bullish', 'bearish', 'rally', 'crash', 'dump', 'pump']
        }
        
    def fetch_crypto_news(self, query, num_articles=15, hours_back=48):
        """Fetch news crypto con filtri temporali"""
        rss_url = f"https://news.google.com/rss/search?q={quote(query)}+crypto&hl=en-US&gl=US&ceid=US:en"
        feed = feedparser.parse(rss_url)
        
        cutoff_time = datetime.now() - timedelta(hours=hours_back)
        recent_articles = []
        
        for item in feed.entries:
            try:
                published = datetime(*item.published_parsed[:6])
                if published >= cutoff_time:
                    content = self.fetch_article_content(item.link)
                    
                    # Filtra articoli rilevanti per crypto
                    if self.is_crypto_related(content.lower() + " " + item.title.lower()):
                        recent_articles.append({
                            "title": item.title,
                            "link": item.link,
                            "published": published,
                            "content": content,
                            "source": getattr(item, 'source', {}).get('title', 'Unknown'),
                            "query": query,
                            "crypto_category": self.detect_crypto_category(item.title + " " + content)
                        })
                        
                    if len(recent_articles) >= num_articles:
                        break
            except:
                continue
                
        return recent_articles

    def is_crypto_related(self, text):
        """Verifica se il testo è relativo alle crypto"""
        crypto_terms = [
            'crypto', 'bitcoin', 'btc', 'ethereum', 'eth', 'blockchain',
            'defi', 'nft', 'digital currency', 'cryptocurrency',
            'binance', 'coinbase', 'kraken', 'exchange',
            'wallet', 'mining', 'token', 'coin'
        ]
        return any(term in text.lower() for term in crypto_terms)

    def detect_crypto_category(self, text):
        """Rileva la categoria crypto dell'articolo"""
        text_lower = text.lower()
        categories = []
        
        for category, keywords in self.crypto_keywords.items():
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
            
            # Rimuovi elementi non necessari
            for element in soup(['script', 'style', 'nav', 'header', 'footer']):
                element.decompose()
            
            # Cerca contenuto principale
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
            
            # Pulizia del testo
            content = re.sub(r'\s+', ' ', content)
            return content.strip()[:5000]
            
        except requests.RequestException:
            return ""

    def analyze_sentiment_advanced(self, text):
        """Analisi sentiment multi-strato per crypto"""
        if not text.strip():
            return 0.0, 'Neutral', 0.0
        
        # 1. VADER per sentiment generale
        vader_scores = self.analyzer.polarity_scores(text)
        vader_polarity = vader_scores['compound']
        
        # 2. FinBERT per analisi finanziaria
        inputs = finbert_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = finbert_model(**inputs)
        
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1).numpy()[0]
        finbert_index = np.argmax(probabilities)
        finbert_confidence = probabilities[finbert_index]
        
        # 3. TextBlob per polarità soggettiva
        blob = TextBlob(text)
        textblob_polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Sentiment combinato (pesato)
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

    def extract_crypto_specific_phrases(self, text):
        """Estrae frasi specifiche per crypto"""
        blob = TextBlob(text)
        
        # Cerca pattern specifici crypto
        patterns = [
            r'\b(?:price|target|forecast|prediction).*?\$?\d+',
            r'\b(?:bullish|bearish|rally|crash|dump|pump)\b',
            r'\b(?:support|resistance).*?\$?\d+',
            r'\b(?:breaking|urgent|alert).*?(?:bitcoin|ethereum|crypto)',
            r'\b(?:sec|regulation|legal|law).*?crypto'
        ]
        
        found_phrases = []
        for pattern in patterns:
            matches = re.findall(pattern, text.lower())
            found_phrases.extend(matches)
        
        return list(set(found_phrases))[:8]

    def analyze_crypto_urgency(self, article):
        """Analizza urgenza specifica per crypto"""
        title_lower = article['title'].lower()
        content_lower = article['content'].lower()
        
        crypto_urgency_keywords = {
            'immediate': ['breaking', 'urgent', 'critical', 'alert', 'flash crash', 'flash pump'],
            'price_action': ['price target', 'breakout', 'breakdown', 'resistance', 'support'],
            'regulation': ['sec lawsuit', 'regulation news', 'legal action', 'ban', 'approval'],
            'technology': ['hard fork', 'upgrade', 'mainnet', 'launch', 'airdrop'],
            'market_move': ['rally', 'crash', 'surge', 'plunge', 'volatility', 'liquidat'],
            'opportunity': ['buy opportunity', 'discount', 'undervalued', 'bullish pattern']
        }
        
        urgency_score = 0
        urgency_factors = []
        
        for category, keywords in crypto_urgency_keywords.items():
            count = sum(1 for keyword in keywords if keyword in title_lower or keyword in content_lower)
            if count > 0:
                urgency_factors.append(category)
                urgency_score += count * 2  # Peso maggiore per crypto
        
        return urgency_score, urgency_factors

    def generate_crypto_48h_forecast(self, articles):
        """Genera previsioni crypto per le prossime 48 ore"""
        if not articles:
            return "Nessun dato sufficiente per generare previsioni crypto"
        
        total_sentiment_score = 0
        total_urgency = 0
        crypto_categories = {}
        key_events = []
        
        for article in articles:
            sentiment_score, sentiment, subjectivity = self.analyze_sentiment_advanced(
                article['title'] + " " + article['content']
            )
            urgency_score, urgency_factors = self.analyze_crypto_urgency(article)
            crypto_phrases = self.extract_crypto_specific_phrases(article['content'])
            
            total_sentiment_score += sentiment_score
            total_urgency += urgency_score
            
            # Aggiorna statistiche per categoria
            for category in article['crypto_category']:
                crypto_categories[category] = crypto_categories.get(category, 0) + 1
            
            # Identifica eventi rilevanti
            if urgency_score > 3 or abs(sentiment_score) > 0.4:
                key_events.append({
                    'title': article['title'],
                    'sentiment': sentiment,
                    'sentiment_score': sentiment_score,
                    'urgency_factors': urgency_factors,
                    'crypto_phrases': crypto_phrases,
                    'categories': article['crypto_category'],
                    'source': article['source'],
                    'published': article['published']
                })
        
        avg_sentiment = total_sentiment_score / len(articles)
        avg_urgency = total_urgency / len(articles)
        
        # Genera raccomandazioni crypto-specifiche
        recommendations = self.generate_crypto_recommendations(avg_sentiment, avg_urgency, crypto_categories)
        
        return {
            'overall_sentiment': 'Positive' if avg_sentiment > 0.1 else 'Negative' if avg_sentiment < -0.1 else 'Neutral',
            'sentiment_score': avg_sentiment,
            'urgency_level': avg_urgency,
            'crypto_categories': dict(sorted(crypto_categories.items(), key=lambda x: x[1], reverse=True)[:5]),
            'key_events': key_events[:5],
            'recommendations': recommendations,
            'articles_analyzed': len(articles),
            'analysis_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    def generate_crypto_recommendations(self, sentiment, urgency, categories):
        """Genera raccomandazioni specifiche per crypto"""
        recommendations = []
        
        # Raccomandazioni basate su sentiment
        if sentiment > 0.3 and urgency > 2.5:
            recommendations.append("🚀 **TREND BULLISH FORTE** - Considera entry long su Bitcoin/ETH")
        elif sentiment > 0.2:
            recommendations.append("📈 **SENTIMENT POSITIVO** - Buon momento per DCA o accumulo")
        elif sentiment < -0.3 and urgency > 2.5:
            recommendations.append("🔻 **TREND BEARISH FORTE** - Considera short o uscite parziali")
        elif sentiment < -0.2:
            recommendations.append("📉 **SENTIMENT NEGATIVO** - Riduci esposizione o aspetta bottom")
        else:
            recommendations.append("⚖️ **MERCATO STABILE** - Strategia di accumulo consigliata")
        
        # Raccomandazioni basate su urgenza
        if urgency > 3:
            recommendations.append("🎯 **ALTA VOLATILITÀ ATTESA** - Prepra liquidità per opportunità")
        elif urgency > 2:
            recommendations.append("📊 **AUMENTO ATTIVITÀ** - Monitora closely i livelli chiave")
        
        # Raccomandazioni basate su categorie
        top_category = max(categories.items(), key=lambda x: x[1])[0] if categories else None
        
        if top_category == 'regulation':
            recommendations.append("⚖️ **ATTENZIONE A REGOLAZIONI** - Potenziale impatto su tutto il mercato")
        elif top_category == 'bitcoin':
            recommendations.append("₿ **BITCOIN DOMINANTE** - Focus su BTC come market leader")
        elif top_category == 'defi':
            recommendations.append("🔄 **ATTIVITÀ DeFi** - Opportunità in yield farming e lending")
        elif top_category == 'nft':
            recommendations.append("🖼️ **MERCATO NFT ATTIVO** - Valuta opportunità in blue-chip NFT")
        
        return recommendations

    def create_crypto_executive_summary(self, forecast):
        """Crea report esecutivo per crypto"""
        summary = f"""
🎯 CRYPTO MARKET REPORT - PROSSIME 48 ORE 🎯
Data analisi: {forecast['analysis_time']}
Articoli analizzati: {forecast['articles_analyzed']}

📊 SENTIMENT OVERALL: {forecast['overall_sentiment']} (score: {forecast['sentiment_score']:.2f})
🚨 LIVELLO URGENZA: {forecast['urgency_level']:.1f}/5

🏷️ CATEGORIE PRINCIPALI:
"""
        for category, count in forecast['crypto_categories'].items():
            percentage = (count / forecast['articles_analyzed']) * 100
            summary += f"• {category.title()}: {count} articoli ({percentage:.1f}%)\n"
        
        summary += "\n🎯 RACCOMANDAZIONI OPERATIVE:\n"
        for rec in forecast['recommendations']:
            summary += f"• {rec}\n"
        
        if forecast['key_events']:
            summary += "\n📈 EVENTI CHIAVE DA MONITORARE:\n"
            for event in forecast['key_events']:
                sentiment_icon = "🟢" if event['sentiment'] == 'Positive' else "🔴" if event['sentiment'] == 'Negative' else "🟡"
                summary += f"{sentiment_icon} {event['title'][:70]}...\n"
                summary += f"   📍 Categorie: {', '.join(event['categories'][:3])}\n"
                if event['crypto_phrases']:
                    summary += f"   🔍 Key phrases: {', '.join(event['crypto_phrases'][:2])}\n"
        
        return summary

def main():
    analyzer = CryptoNewsAnalyzer()
    
    # Query specifiche per crypto
    crypto_queries = [
        "Bitcoin BTC price",
        "Ethereum ETH news", 
        "crypto market analysis",
        "blockchain technology",
        "crypto regulation",
        "DeFi decentralized finance",
        "NFT market",
        "crypto investment",
        "bitcoin etf",
        "cryptocurrency news"
    ]
    
    print("🔍 Raccolta e analisi news crypto in corso...")
    all_articles = []
    
    for query in crypto_queries:
        print(f"📰 Cercando: {query}")
        articles = analyzer.fetch_crypto_news(query, num_articles=8, hours_back=48)
        all_articles.extend(articles)
        print(f"   Trovati {len(articles)} articoli crypto recenti")
    
    print(f"\n📊 Totale articoli crypto da analizzare: {len(all_articles)}")
    
    if not all_articles:
        print("❌ Nessun articolo crypto recente trovato")
        return
    
    # Analisi avanzata
    print("\n🧠 Analisi sentiment e urgenza crypto...")
    forecast = analyzer.generate_crypto_48h_forecast(all_articles)
    
    # Report esecutivo
    print("\n" + "="*80)
    print(analyzer.create_crypto_executive_summary(forecast))
    print("="*80)
    
    # Salva report dettagliato
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    with open(f"crypto_report_{timestamp}.json", 'w') as f:
        json.dump(forecast, f, indent=2, default=str)
    
    print(f"\n💾 Report crypto dettagliato salvato come: crypto_report_{timestamp}.json")

if __name__ == "__main__":
    main()
