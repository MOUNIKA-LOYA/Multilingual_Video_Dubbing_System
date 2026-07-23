// DOM Elements
const uploadBox = document.getElementById('uploadBox');
const videoInput = document.getElementById('videoInput');
const uploadPreview = document.getElementById('uploadPreview');
const previewVideo = document.getElementById('previewVideo');
const previewFilename = document.getElementById('previewFilename');
const removeBtn = document.getElementById('removeBtn');
const controlsContainer = document.getElementById('controlsContainer');
const processBtn = document.getElementById('processBtn');
const progressContainer = document.getElementById('progressContainer');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const resultContainer = document.getElementById('resultContainer');
const errorContainer = document.getElementById('errorContainer');
const errorMessage = document.getElementById('errorMessage');
const downloadBtn = document.getElementById('downloadBtn');
const resetBtn = document.getElementById('resetBtn');
const resultVideo = document.getElementById('resultVideo');

let uploadedFile = null;
let uploadedFilename = null;

// Upload box click handler
uploadBox.addEventListener('click', () => {
    videoInput.click();
});

// Drag and drop handlers
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.style.borderColor = '#6366f1';
    uploadBox.style.background = '#f9fafb';
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.style.borderColor = '#e5e7eb';
    uploadBox.style.background = '#ffffff';
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.style.borderColor = '#e5e7eb';
    uploadBox.style.background = '#ffffff';
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect(files[0]);
    }
});

// File input change handler
videoInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

// Handle file selection
function handleFileSelect(file) {
    // Validate file type
    const allowedTypes = ['video/mp4', 'video/avi', 'video/quicktime', 'video/x-matroska', 'video/webm'];
    if (!allowedTypes.some(type => file.type.includes(type.split('/')[1]))) {
        showError('Please upload a valid video file (MP4, AVI, MOV, MKV, or WebM)');
        return;
    }
    
    // Validate file size (500MB)
    if (file.size > 500 * 1024 * 1024) {
        showError('File size must be less than 500MB');
        return;
    }
    
    uploadedFile = file;
    uploadedFilename = file.name;
    
    // Show preview
    const url = URL.createObjectURL(file);
    previewVideo.src = url;
    previewFilename.textContent = file.name;
    uploadBox.style.display = 'none';
    uploadPreview.style.display = 'block';
    controlsContainer.style.display = 'block';
    
    // Upload file to server
    uploadFileToServer(file);
}

// Remove file handler
removeBtn.addEventListener('click', () => {
    resetUpload();
});

// Reset upload
function resetUpload() {
    uploadedFile = null;
    uploadedFilename = null;
    uploadBox.style.display = 'block';
    uploadPreview.style.display = 'none';
    controlsContainer.style.display = 'none';
    progressContainer.style.display = 'none';
    resultContainer.style.display = 'none';
    errorContainer.style.display = 'none';
    videoInput.value = '';
    if (previewVideo.src) {
        URL.revokeObjectURL(previewVideo.src);
        previewVideo.src = '';
    }
    // Reset result video
    if (resultVideo.src) {
        resultVideo.pause();
        resultVideo.src = '';
        resultVideo.load();
    }
}

// Upload file to server
async function uploadFileToServer(file) {
    const formData = new FormData();
    formData.append('video', file);
    
    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        if (data.success) {
            uploadedFilename = data.filename;
        } else {
            showError(data.error || 'Failed to upload file');
            resetUpload();
        }
    } catch (error) {
        showError('Error uploading file: ' + error.message);
        resetUpload();
    }
}

// Process button handler
processBtn.addEventListener('click', async () => {
    if (!uploadedFilename) {
        showError('Please upload a video first');
        return;
    }
    
    const targetLang = document.getElementById('targetLang').value;
    
    // Hide controls and show progress
    controlsContainer.style.display = 'none';
    resultContainer.style.display = 'none';
    errorContainer.style.display = 'none';
    progressContainer.style.display = 'block';
    
    // Disable process button
    processBtn.disabled = true;
    processBtn.querySelector('.btn-text').style.display = 'none';
    processBtn.querySelector('.btn-loader').style.display = 'block';
    
    // Simulate progress
    let progress = 0;
    const progressInterval = setInterval(() => {
        progress += Math.random() * 15;
        if (progress > 90) progress = 90;
        progressFill.style.width = progress + '%';
    }, 500);
    
    try {
        const response = await fetch('/dub', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                filename: uploadedFilename,
                target_lang: targetLang
            })
        });
        
        clearInterval(progressInterval);
        progressFill.style.width = '100%';
        
        const data = await response.json();
        
        if (data.success) {
            // Show success
            setTimeout(() => {
                progressContainer.style.display = 'none';
                resultContainer.style.display = 'block';
                
                // Set video source for playback
                const videoUrl = `/video/${data.output_file}`;
                resultVideo.src = videoUrl;
                resultVideo.load(); // Reload video element
                
                // Set download link
                downloadBtn.href = `/download/${data.output_file}`;
                document.getElementById('resultMessage').textContent = data.message;
                
                // Scroll to result
                resultContainer.scrollIntoView({ behavior: 'smooth', block: 'center' });
            }, 500);
        } else {
            showError(data.error || 'Dubbing failed');
        }
    } catch (error) {
        clearInterval(progressInterval);
        showError('Error processing video: ' + error.message);
    } finally {
        // Re-enable process button
        processBtn.disabled = false;
        processBtn.querySelector('.btn-text').style.display = 'inline';
        processBtn.querySelector('.btn-loader').style.display = 'none';
    }
});

// Reset button handler
resetBtn.addEventListener('click', () => {
    resetUpload();
    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
});

// Show error
function showError(message) {
    errorMessage.textContent = message;
    errorContainer.style.display = 'block';
    controlsContainer.style.display = 'none';
    progressContainer.style.display = 'none';
    resultContainer.style.display = 'none';
    
    // Scroll to error
    errorContainer.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// Smooth scroll for anchor links
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({
                behavior: 'smooth',
                block: 'start'
            });
        }
    });
});

// Check model status on load
window.addEventListener('load', async () => {
    try {
        const response = await fetch('/status');
        const data = await response.json();
        if (!data.models_loaded) {
            console.log('Models are still loading...');
        }
    } catch (error) {
        console.error('Error checking status:', error);
    }
});