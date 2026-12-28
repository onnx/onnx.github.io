// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0

fetch("js/news.json")
    .then(r => r.json())
    .then(data => {
        var newsData = '';
        data["newsContent"].forEach(function(value, index) {
            if (index != 0) {
                newsData += '<hr class="border-top my-0 mx-15 w-100"/>'
            }
            newsData += '<div class="col-12 py-md-5 py-4" id="' + value.newsId + '">';
            newsData += '<p class="mb-2 text-uppercase">' + value.newsDate + '</p>';
            if (value.newsTitle.length != 0) {
                newsData += '<h2 class="news-subheading blue-text bold-text">' + value.newsTitle + '</h2>';
            } else {
                newsData += '<h2 class="news-subheading blue-text bold-text">' + value.newsShortTitle + '</h2>';
            }
            newsData += '<p class="text-break">' + value.newsDescription + '</p>';
            newsData += '<a target="_blank" aria-label="' + value.newsLinkText + ' - ' + value.newsShortTitle + '" class="link subheading-6" href="' + value.newsLinkURL + '"><span class="link-content">' + value.newsLinkText + '</span><span class="link-arrow fa fa-angle-right"></span></a>';
            newsData += '</div>';
        });
        const wrapper = document.getElementById('newsWrapper');
        wrapper.insertAdjacentHTML('beforeend', newsData);
        wrapper.style.opacity = '0';
        wrapper.style.transition = 'opacity 0.2s';
        requestAnimationFrame(() => wrapper.style.opacity = '1');
    });
