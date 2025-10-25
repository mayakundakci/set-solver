// Set Solver JavaScript functionality

document.addEventListener('DOMContentLoaded', function() {
    const imageInput = document.getElementById('imageInput');
    const cameraBtn = document.getElementById('cameraBtn');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const results = document.getElementById('results');
    const hints = document.getElementById('hints');
    const resultsContent = document.getElementById('resultsContent');
    const hintsContent = document.getElementById('hintsContent');
    const closeResults = document.getElementById('closeResults');
    const closeHints = document.getElementById('closeHints');
    const nextHint = document.getElementById('nextHint');
    
    // Camera elements
    const cameraModal = document.getElementById('cameraModal');
    const video = document.getElementById('video');
    const canvas = document.getElementById('canvas');
    const captureBtn = document.getElementById('captureBtn');
    const closeCamera = document.getElementById('closeCamera');
    const cancelCamera = document.getElementById('cancelCamera');
    
    let currentAnalysis = null;
    let currentHintIndex = 0;
    let stream = null;
    
    // Image upload handling
    imageInput.addEventListener('change', function(e) {
        const file = e.target.files[0];
        if (file) {
            console.log('Image selected:', file.name);
            analyzeBtn.disabled = false;
        }
    });
    
    // Camera functionality
    cameraBtn.addEventListener('click', async function() {
        try {
            // Request camera access
            stream = await navigator.mediaDevices.getUserMedia({ 
                video: { 
                    facingMode: 'environment', // Use back camera if available
                    width: { ideal: 1280 },
                    height: { ideal: 720 }
                } 
            });
            
            video.srcObject = stream;
            cameraModal.style.display = 'block';
            
        } catch (error) {
            console.error('Error accessing camera:', error);
            alert('Unable to access camera. Please check permissions and try again.');
        }
    });
    
    // Capture photo
    captureBtn.addEventListener('click', function() {
        const context = canvas.getContext('2d');
        
        // Set canvas size to match video
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        
        // Draw video frame to canvas
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        
        // Convert canvas to blob and create file
        canvas.toBlob(function(blob) {
            const file = new File([blob], 'camera-photo.jpg', { type: 'image/jpeg' });
            
            // Create a new FileList-like object
            const dataTransfer = new DataTransfer();
            dataTransfer.items.add(file);
            imageInput.files = dataTransfer.files;
            
            // Close camera and enable analyze button
            closeCameraModal();
            analyzeBtn.disabled = false;
            
            console.log('Photo captured and ready for analysis');
        }, 'image/jpeg', 0.8);
    });
    
    // Close camera modal
    function closeCameraModal() {
        cameraModal.style.display = 'none';
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            stream = null;
        }
    }
    
    // Close camera event listeners
    closeCamera.addEventListener('click', closeCameraModal);
    cancelCamera.addEventListener('click', closeCameraModal);
    
    // Close camera when clicking outside modal
    cameraModal.addEventListener('click', function(e) {
        if (e.target === cameraModal) {
            closeCameraModal();
        }
    });
    
    // Analyze button functionality
    analyzeBtn.addEventListener('click', async function() {
        if (!imageInput.files[0]) {
            alert('Please select an image first');
            return;
        }
        
        analyzeBtn.textContent = 'Analyzing...';
        analyzeBtn.disabled = true;
        
        try {
            // Convert image to base64
            const file = imageInput.files[0];
            const base64 = await fileToBase64(file);
            
            // Send to backend
            const response = await fetch('/analyze', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ image: base64 })
            });
            
            const result = await response.json();
            currentAnalysis = result;
            displayResults(result);
            
        } catch (error) {
            console.error('Error analyzing image:', error);
            alert('Error analyzing image. Please try again.');
        } finally {
            analyzeBtn.textContent = 'Analyze';
            analyzeBtn.disabled = false;
        }
    });
    
    // Display results
    function displayResults(result) {
        results.style.display = 'block';
        
        let html = '';
        
        if (result.error) {
            html = `<div class="error">${result.error}</div>`;
        } else {
            const setsCount = result.sets ? result.sets.length : 0;
            
            if (setsCount > 0) {
                html = `
                    <div class="sets-summary sets-found">
                        🎯 ${setsCount} set${setsCount === 1 ? '' : 's'} found!
                    </div>
                    <p>Click "Get Hint" below to reveal the cards one by one.</p>
                `;
                
                // Show hint button
                nextHint.style.display = 'inline-block';
                nextHint.textContent = 'Get Hint';
                currentHintIndex = 0;
            } else {
                html = `
                    <div class="sets-summary no-sets">
                        ❌ No sets found
                    </div>
                    <p>Try rearranging the cards or adding more cards to the image.</p>
                `;
                nextHint.style.display = 'none';
            }
            
            // Show detected cards
            if (result.cards && result.cards.length > 0) {
                html += `
                    <h4>Detected Cards (${result.cards.length}):</h4>
                    <div class="card-grid">
                `;
                
                result.cards.forEach((card, index) => {
                    html += `
                        <div class="card-item" data-card-index="${index}">
                            <strong>Card ${index + 1}</strong><br>
                            Shape: ${card.shape}<br>
                            Color: ${card.color}<br>
                            Number: ${card.number}<br>
                            Shading: ${card.shading}
                        </div>
                    `;
                });
                
                html += '</div>';
            }
        }
        
        resultsContent.innerHTML = html;
    }
    
    // Hint system
    nextHint.addEventListener('click', function() {
        if (!currentAnalysis || !currentAnalysis.sets || currentAnalysis.sets.length === 0) {
            return;
        }
        
        hints.style.display = 'block';
        
        const sets = currentAnalysis.sets;
        const currentSet = sets[0]; // Use first set for hints
        
        if (currentHintIndex < currentSet.length) {
            const cardIndex = currentSet[currentHintIndex];
            const card = currentAnalysis.cards[cardIndex];
            
            hintsContent.innerHTML = `
                <div class="hint-text">
                    <strong>Hint ${currentHintIndex + 1}:</strong> 
                    One of the cards in the set is Card ${cardIndex + 1} 
                    (${card.shape}, ${card.color}, ${card.number}, ${card.shading})
                </div>
            `;
            
            // Highlight the card
            const cardElement = document.querySelector(`[data-card-index="${cardIndex}"]`);
            if (cardElement) {
                cardElement.classList.add('highlighted');
            }
            
            currentHintIndex++;
            
            if (currentHintIndex >= currentSet.length) {
                nextHint.textContent = 'Complete!';
                nextHint.disabled = true;
                hintsContent.innerHTML += `
                    <div class="hint-text" style="background: #d4edda; border-left-color: #28a745;">
                        🎉 That's the complete set! All three cards have been revealed.
                    </div>
                `;
            } else {
                nextHint.textContent = 'Next Hint';
            }
        }
    });
    
    // Close buttons
    closeResults.addEventListener('click', function() {
        results.style.display = 'none';
    });
    
    closeHints.addEventListener('click', function() {
        hints.style.display = 'none';
        // Remove highlights
        document.querySelectorAll('.card-item.highlighted').forEach(item => {
            item.classList.remove('highlighted');
        });
    });
    
    // Helper function to convert file to base64
    function fileToBase64(file) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.readAsDataURL(file);
            reader.onload = () => resolve(reader.result);
            reader.onerror = error => reject(error);
        });
    }
});