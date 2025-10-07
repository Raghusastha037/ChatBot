import os
from pinecone import Pinecone, ServerlessSpec
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class IndianRestaurantRAGChatbot:
    def __init__(self, pinecone_api_key: str):
        """Initialize the chatbot with Pinecone vector database"""
        print("Initializing Pinecone...")
        self.pc = Pinecone(api_key=pinecone_api_key)
        self.index_name = "indian-restaurant"
        
        print("Initializing TF-IDF vectorizer...")
        self.vectorizer = TfidfVectorizer(
            max_features=300,
            ngram_range=(1, 3),  # Include trigrams for better matching
            stop_words='english',
            min_df=1,  # Include all terms
            sublinear_tf=True,  # Use sublinear term frequency scaling
            norm='l2'  # L2 normalization
        )
        
        self.knowledge_base = [
            # Appetizers/Starters
            {"id": "app1", "text": "Samosa costs ₹60. It's crispy fried pastry filled with spiced potatoes and peas, served with mint chutney and tamarind sauce.", "category": "appetizer"},
            {"id": "app2", "text": "Paneer Tikka is priced at ₹180. It's marinated cottage cheese cubes grilled in tandoor with bell peppers and onions.", "category": "appetizer"},
            {"id": "app3", "text": "Chicken 65 costs ₹220. It's spicy deep-fried chicken pieces marinated with curry leaves and yogurt.", "category": "appetizer"},
            {"id": "app4", "text": "Papadum costs ₹40. It's crispy lentil crackers served with three chutneys - mint, tamarind, and onion.", "category": "appetizer"},
            {"id": "app5", "text": "Veg Spring Roll is priced at ₹120. Crispy rolls stuffed with mixed vegetables and served with sweet chili sauce.", "category": "appetizer"},
            {"id": "app6", "text": "Chicken Tikka costs ₹240. Boneless chicken marinated in yogurt and spices, grilled in tandoor.", "category": "appetizer"},
            {"id": "app7", "text": "Hara Bhara Kabab is ₹150. Spinach and green peas patties with aromatic spices, pan-fried to perfection.", "category": "appetizer"},
            
            # Main Course - Vegetarian
            {"id": "veg1", "text": "Paneer Butter Masala is ₹240. It's cottage cheese in rich creamy tomato gravy with butter and kasuri methi.", "category": "vegetarian"},
            {"id": "veg2", "text": "Dal Makhani costs ₹180. It's black lentils cooked overnight with butter, cream and aromatic spices.", "category": "vegetarian"},
            {"id": "veg3", "text": "Palak Paneer is priced at ₹220. It's cottage cheese cubes in smooth spinach gravy with spices.", "category": "vegetarian"},
            {"id": "veg4", "text": "Chole Bhature costs ₹150. It's spicy chickpea curry served with fluffy deep-fried bread.", "category": "vegetarian"},
            {"id": "veg5", "text": "Aloo Gobi is ₹160. Potatoes and cauliflower cooked with tomatoes, onions, and traditional spices.", "category": "vegetarian"},
            {"id": "veg6", "text": "Shahi Paneer costs ₹260. Cottage cheese in rich cashew and cream based gravy with mild spices.", "category": "vegetarian"},
            {"id": "veg7", "text": "Baingan Bharta is priced at ₹190. Roasted eggplant mashed and cooked with onions, tomatoes, and spices.", "category": "vegetarian"},
            {"id": "veg8", "text": "Malai Kofta costs ₹230. Deep-fried potato and paneer dumplings in creamy tomato gravy.", "category": "vegetarian"},
            {"id": "veg9", "text": "Kadai Paneer is ₹240. Cottage cheese cooked with bell peppers, onions, and tomatoes in kadai spices.", "category": "vegetarian"},
            
            # Main Course - Non-Vegetarian
            {"id": "nonveg1", "text": "Butter Chicken costs ₹280. It's tender chicken pieces in rich tomato cream gravy with aromatic spices.", "category": "non-vegetarian"},
            {"id": "nonveg2", "text": "Chicken Biryani is ₹260. It's fragrant basmati rice layered with spiced chicken, served with raita.", "category": "non-vegetarian"},
            {"id": "nonveg3", "text": "Mutton Rogan Josh is priced at ₹350. It's Kashmiri lamb curry cooked in yogurt and aromatic spices.", "category": "non-vegetarian"},
            {"id": "nonveg4", "text": "Fish Curry costs ₹300. It's fresh fish cooked in coconut-based curry with tamarind and spices.", "category": "non-vegetarian"},
            {"id": "nonveg5", "text": "Chicken Tikka Masala is ₹290. Grilled chicken pieces in spiced tomato and cream sauce.", "category": "non-vegetarian"},
            {"id": "nonveg6", "text": "Lamb Biryani costs ₹380. Aromatic basmati rice with tender lamb pieces, saffron, and whole spices.", "category": "non-vegetarian"},
            {"id": "nonveg7", "text": "Chicken Korma is priced at ₹270. Mild curry with chicken in creamy cashew and yogurt gravy.", "category": "non-vegetarian"},
            {"id": "nonveg8", "text": "Prawn Masala costs ₹400. Jumbo prawns cooked in spicy onion-tomato gravy with coastal spices.", "category": "non-vegetarian"},
            {"id": "nonveg9", "text": "Tandoori Chicken Full is ₹450. Whole chicken marinated in yogurt and tandoori spices, grilled in clay oven.", "category": "non-vegetarian"},
            
            # Breads
            {"id": "bread1", "text": "Butter Naan costs ₹50. It's soft leavened bread brushed with butter, baked in tandoor.", "category": "bread"},
            {"id": "bread2", "text": "Garlic Naan is ₹60. It's naan topped with fresh garlic and coriander.", "category": "bread"},
            {"id": "bread3", "text": "Tandoori Roti costs ₹30. It's whole wheat flatbread cooked in clay oven.", "category": "bread"},
            {"id": "bread4", "text": "Cheese Naan is priced at ₹80. Naan stuffed with mozzarella cheese and herbs.", "category": "bread"},
            {"id": "bread5", "text": "Laccha Paratha costs ₹45. Multi-layered whole wheat bread brushed with ghee.", "category": "bread"},
            {"id": "bread6", "text": "Plain Naan is ₹40. Classic leavened flatbread baked in tandoor.", "category": "bread"},
            {"id": "bread7", "text": "Kulcha costs ₹55. Soft bread stuffed with spiced potatoes or onions.", "category": "bread"},
            
            # Rice Dishes
            {"id": "rice1", "text": "Jeera Rice costs ₹120. Basmati rice tempered with cumin seeds and ghee.", "category": "rice"},
            {"id": "rice2", "text": "Veg Pulao is priced at ₹150. Aromatic rice cooked with mixed vegetables and whole spices.", "category": "rice"},
            {"id": "rice3", "text": "Plain Steamed Rice costs ₹80. Perfectly cooked basmati rice.", "category": "rice"},
            {"id": "rice4", "text": "Veg Biryani is ₹220. Layered rice with mixed vegetables, saffron, and aromatic spices.", "category": "rice"},
            
            # Desserts
            {"id": "dessert1", "text": "Gulab Jamun is ₹80. It's soft milk dumplings soaked in rose-flavored sugar syrup.", "category": "dessert"},
            {"id": "dessert2", "text": "Rasmalai costs ₹90. It's cottage cheese dumplings in sweetened thickened milk with cardamom and saffron.", "category": "dessert"},
            {"id": "dessert3", "text": "Kulfi is priced at ₹70. It's traditional Indian ice cream with pistachios and cardamom flavors.", "category": "dessert"},
            {"id": "dessert4", "text": "Gajar Halwa costs ₹100. Sweet carrot pudding cooked with milk, ghee, and dry fruits.", "category": "dessert"},
            {"id": "dessert5", "text": "Kheer is ₹80. Rice pudding cooked in milk with cardamom and garnished with nuts.", "category": "dessert"},
            
            # Beverages
            {"id": "bev1", "text": "Masala Chai costs ₹40. Traditional Indian tea brewed with milk and aromatic spices.", "category": "beverage"},
            {"id": "bev2", "text": "Lassi is priced at ₹60. Sweet or salted yogurt-based drink, refreshing and creamy.", "category": "beverage"},
            {"id": "bev3", "text": "Mango Lassi costs ₹80. Yogurt smoothie blended with fresh mango pulp.", "category": "beverage"},
            {"id": "bev4", "text": "Fresh Lime Soda is ₹50. Refreshing drink with fresh lime juice and soda.", "category": "beverage"},
            {"id": "bev5", "text": "Filter Coffee costs ₹50. South Indian style strong coffee with milk.", "category": "beverage"},
            {"id": "bev6", "text": "Soft Drinks are ₹40. Coke, Pepsi, Sprite, Fanta, Thumbs Up available.", "category": "beverage"},
            
            # Restaurant Information
            {"id": "hours1", "text": "Our restaurant hours are Monday-Thursday 11:00 AM to 10:00 PM, Friday-Saturday 11:00 AM to 11:00 PM, and Sunday 12:00 PM to 9:00 PM.", "category": "hours"},
            {"id": "location1", "text": "Spice Kitchen is located at 456 Gandhi Road, Commercial Street, Bangalore 560001. Easily accessible by metro and bus.", "category": "location"},
            {"id": "phone1", "text": "You can call us at +91 80 1234 5678 for any inquiries or reservations. WhatsApp orders available at +91 98765 43210.", "category": "contact"},
            {"id": "reservation1", "text": "We accept reservations for parties of 4 or more. You can call us or book online through our website or Zomato.", "category": "reservation"},
            {"id": "specials1", "text": "Daily specials: Monday thali special ₹199, Wednesday unlimited biryani ₹299, Saturday family dinner combo at 20% off, Sunday brunch buffet ₹399.", "category": "specials"},
            {"id": "dietary1", "text": "We offer Jain food options without onion and garlic. We also have separate vegetarian and non-vegetarian kitchens. Vegan options available on request.", "category": "dietary"},
            {"id": "delivery1", "text": "We offer delivery through Swiggy, Zomato, and our own delivery service. Minimum order ₹200. Free delivery above ₹500. Average delivery time 30-45 minutes.", "category": "delivery"},
            {"id": "takeaway1", "text": "Takeaway orders available. Call ahead for faster pickup. 10% discount on takeaway orders above ₹500.", "category": "takeaway"},
            {"id": "combo1", "text": "Lunch combo ₹249: Choice of curry + 2 rotis/rice + dal + salad + dessert. Available 12 PM to 3 PM on weekdays.", "category": "combo"},
            {"id": "combo2", "text": "Family combo ₹999: 2 curries (veg/non-veg) + 1 biryani + 4 naans + raita + 2 desserts. Serves 4 people.", "category": "combo"},
            {"id": "parking1", "text": "Free parking available for customers. Valet parking service available on weekends and peak hours.", "category": "parking"},
            {"id": "payment1", "text": "We accept cash, all major credit/debit cards, UPI (Google Pay, PhonePe, Paytm), and digital wallets. No service charge on online payments.", "category": "payment"},
            {"id": "hygiene1", "text": "We maintain highest hygiene standards. FSSAI certified kitchen. Regular sanitization. Staff with health certificates. Open kitchen concept.", "category": "hygiene"},
            {"id": "seating1", "text": "Seating capacity 80 people. AC dining hall, family rooms available. Outdoor seating area. Private dining for parties up to 20 people.", "category": "seating"},
            {"id": "catering1", "text": "Catering services available for parties, weddings, corporate events. Customized menus. Minimum order 50 people. Advance booking required.", "category": "catering"},
        ]
        
        self._setup_pinecone_index()
        self._index_knowledge_base()
    
    def _setup_pinecone_index(self):
        """Setup Pinecone index - Compatible with pinecone-client>=3.0.0"""
        try:
            existing_indexes = [index.name for index in self.pc.list_indexes()]
            
            if self.index_name in existing_indexes:
                print(f"Index '{self.index_name}' already exists.")
                # Delete and recreate to ensure clean state
                print("Deleting old index...")
                self.pc.delete_index(self.index_name)
                time.sleep(5)  # Wait for deletion
                existing_indexes = []
            
            if self.index_name not in existing_indexes:
                print(f"Creating new index: {self.index_name}")
                self.pc.create_index(
                    name=self.index_name,
                    dimension=300,
                    metric='cosine',
                    spec=ServerlessSpec(
                        cloud='aws',
                        region='us-east-1'
                    )
                )
                
                # Wait for index to be ready (pinecone-client 3.0.0+)
                print("Waiting for index to be ready...")
                max_wait = 60  # 60 seconds timeout
                waited = 0
                while waited < max_wait:
                    try:
                        desc = self.pc.describe_index(self.index_name)
                        # Access status correctly for pinecone-client 3.0.0+
                        if desc.status.ready:
                            break
                    except:
                        pass
                    time.sleep(2)
                    waited += 2
                
                self.index = self.pc.Index(self.index_name)
                print("✓ Index created successfully!")
                
        except Exception as e:
            print(f"Error setting up Pinecone index: {e}")
            print("\nMake sure you have pinecone-client>=3.0.0:")
            print("  pip install --upgrade 'pinecone-client>=3.0.0'")
            raise
    
    def _index_knowledge_base(self):
        """Index knowledge base"""
        print("Indexing knowledge base...")
        
        # Fit vectorizer on all documents
        all_texts = [doc['text'] for doc in self.knowledge_base]
        
        # Fit the vectorizer
        self.vectorizer.fit(all_texts)
        print(f"Vectorizer vocabulary size: {len(self.vectorizer.vocabulary_)}")
        
        # Transform all documents
        embeddings = self.vectorizer.transform(all_texts).toarray()
        print(f"Embedding shape: {embeddings.shape}")
        
        # Check if embeddings are non-zero
        non_zero_count = np.count_nonzero(embeddings.sum(axis=1))
        print(f"Non-zero embeddings: {non_zero_count}/{len(embeddings)}")
        
        # Prepare vectors
        vectors = []
        for i, doc in enumerate(self.knowledge_base):
            # Get embedding and ensure it's not all zeros
            embedding = embeddings[i]
            
            # Add small noise if all zeros to prevent issues
            if np.sum(np.abs(embedding)) < 1e-10:
                print(f"Warning: Zero embedding for doc {doc['id']}, adding noise")
                embedding = np.random.randn(300) * 0.01
            
            vectors.append({
                'id': doc['id'],
                'values': embedding.tolist(),
                'metadata': {
                    'text': doc['text'],
                    'category': doc['category']
                }
            })
        
        # Upsert in batches
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)
            print(f"Indexed batch {i//batch_size + 1}/{(len(vectors)-1)//batch_size + 1}")
        
        # Wait for indexing to complete
        print("Waiting for index to update...")
        time.sleep(5)
        
        # Verify indexing
        try:
            stats = self.index.describe_index_stats()
            print(f"✓ Successfully indexed! Total vectors: {stats.get('total_vector_count', 'updating...')}")
        except:
            print("✓ Indexing complete! (Stats may take a moment to update)")
    
    def retrieve_relevant_info(self, query: str, top_k: int = 3):
        """Retrieve relevant information from Pinecone"""
        # Generate query embedding
        query_vec = self.vectorizer.transform([query]).toarray()[0]
        
        # Check if query vector is all zeros
        if np.sum(np.abs(query_vec)) < 1e-10:
            print("Warning: Query resulted in zero vector. Using keyword fallback.")
            # Fallback: search by keywords in metadata
            return self._keyword_fallback_search(query, top_k)
        
        print(f"Query vector non-zero elements: {np.count_nonzero(query_vec)}")
        
        # Query Pinecone
        results = self.index.query(
            vector=query_vec.tolist(),
            top_k=top_k,
            include_metadata=True
        )
        
        return results['matches']
    
    def _keyword_fallback_search(self, query: str, top_k: int = 3):
        """Fallback search using keyword matching"""
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        # Score documents by keyword overlap
        scores = []
        for doc in self.knowledge_base:
            text_lower = doc['text'].lower()
            text_words = set(text_lower.split())
            
            # Calculate overlap
            overlap = len(query_words.intersection(text_words))
            
            # Boost score if category matches
            if doc['category'] in query_lower:
                overlap += 5
            
            scores.append({
                'id': doc['id'],
                'score': overlap / max(len(query_words), 1),
                'metadata': {
                    'text': doc['text'],
                    'category': doc['category']
                }
            })
        
        # Sort by score and return top_k
        scores.sort(key=lambda x: x['score'], reverse=True)
        return scores[:top_k]
    
    def generate_response(self, query: str, retrieved_docs: list) -> str:
        """Generate response based on retrieved documents"""
        if not retrieved_docs or (retrieved_docs and retrieved_docs[0]['score'] < 0.01):
            return ("I'm not sure about that specific question. I can help you with:\n"
                   "Menu items (appetizers, vegetarian, non-vegetarian, breads, rice, desserts, beverages)\n"
                   "Prices and combo offers\n"
                   "Restaurant hours and location\n"
                   "Contact and reservations\n"
                   "Delivery and takeaway\n"
                   "Daily specials and promotions\n"
                   "Dietary options (Jain, vegan)\n"
                   "Catering services\n\n"
                   "What would you like to know?")
        
        response = ["Here's what I found:\n"]
        
        for i, doc in enumerate(retrieved_docs, 1):
            text = doc['metadata']['text']
            score = doc['score']
            category = doc['metadata']['category']
            
            # Only show results with meaningful scores
            if score > 0.01:
                response.append(f"{i}. {text}")
                response.append(f"   [Category: {category} | Relevance: {score:.2f}]\n")
        
        if len(response) == 1:  # Only header, no valid results
            return self.generate_response(query, [])
        
        return '\n'.join(response)
    
    def chat(self, user_query: str) -> str:
        """Main chat method"""
        print("\nSearching knowledge base...")
        retrieved_docs = self.retrieve_relevant_info(user_query, top_k=3)
        
        print("Generating response...")
        response = self.generate_response(user_query, retrieved_docs)
        return response


def main():
    print("=" * 80)
    print("Welcome to Spice Kitchen - Indian Restaurant Chatbot".center(80))
    print("=" * 80)
    
    # Get API key
    pinecone_api_key = os.environ.get('PINECONE_API_KEY')
    
    if not pinecone_api_key:
        print("\nPinecone API key not found in environment.")
        pinecone_api_key = input("Enter your Pinecone API key: ").strip()
    
    if not pinecone_api_key:
        print("Error: API key is required!")
        return
    
    try:
        # Initialize chatbot
        print("\nInitializing chatbot...\n")
        chatbot = IndianRestaurantRAGChatbot(pinecone_api_key=pinecone_api_key)
        
        print("\n" + "=" * 80)
        print("\nNamaste! I can help you with:")
        print(" Menu items and prices")
        print(" Appetizers, curries, breads, rice, desserts")
        print(" Beverages and drinks")
        print(" Restaurant hours and location")
        print(" Contact and reservations")
        print(" Delivery and takeaway services")
        print(" Daily specials and combo offers")
        print(" Dietary options (Jain, vegan)")
        print(" Catering services")
        print("\nType 'quit' or 'exit' to end the conversation.\n")
        print("=" * 80)
        
        # Show example queries
        print("\nTry asking:")
        print("  • What appetizers do you have?")
        print("  • How much is butter chicken?")
        print("  • Tell me about vegetarian options")
        print("  • What are your daily specials?")
        print("  • Do you have delivery?")
        print("  • What are your restaurant hours?")
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye', 'goodbye', 'q']:
                print("\nBot: Thank you for visiting Spice Kitchen!")
                print("We look forward to serving you delicious Indian cuisine.")
                print("Call us at +91 80 1234 5678 to place an order!\n")
                break
            
            if not user_input:
                continue
            
            try:
                response = chatbot.chat(user_input)
                print(f"\nBot:\n{response}")
            except Exception as e:
                print(f"\nError processing query: {e}")
                print("Please try again with a different question.")
    
    except Exception as e:
        print(f"\nError initializing chatbot: {e}")
        print("\nTroubleshooting:")
        print("  1. Verify your Pinecone API key is valid")
        print("  2. Check your internet connection")
        print("  3. Install: pip install pinecone-client scikit-learn numpy")
        print("  4. Make sure you're using pinecone-client>=3.0.0")


if __name__ == "__main__":
    main()