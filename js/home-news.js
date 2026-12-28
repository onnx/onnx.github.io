// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0

fetch("js/news.json")
    .then(r => r.json())
    .then(data => {
        var newsData = '';
        data["newsContent"].forEach(function(value, index) {
            if (index < 3) {
                newsData += '<div class="col-12 col-md-4 mb-4 mb-md-0">';
                newsData += '<div class="col-news py-4 px-4 py-lg-5 px-lg-5">';
                newsData += '<h3 class="subheading-3">' + value.newsTitle + '</h3>';
                var len = value.newsDescription.length;
                var str = value.newsDescription.substr(0, 110);
                var lastIndexOf = str.lastIndexOf(" ");
                if (len > 110) {
                    newsData += '<p class="text-break">' + str.substr(0, lastIndexOf) + '…' + '</p>';
                } else {
                    newsData += '<p class="text-break">' + value.newsDescription + '</p>';
                }
                newsData += '<a aria-label="Learn more about ' + value.newsShortTitle + '" class="link" href="./news.html#' + value.newsId + '"><span class="link-content">LEARN MORE</span><span class="link-arrow fa fa-angle-right"></span></a>';
                newsData += '</div>';
                newsData += '</div>';
            }
        });
        document.getElementById('homeNewsWrapper').insertAdjacentHTML('beforeend', newsData);
    });

document.addEventListener('DOMContentLoaded', function() {
    document.querySelectorAll('.news-text').forEach(function(el) {
        var len = el.textContent.length;
        var str = el.textContent.substr(0, 80);
        var lastIndexOf = str.lastIndexOf(" ");
        if (len > 80) {
            el.textContent = str.substr(0, lastIndexOf) + '…';
        }
    });
});
