// 主JavaScript文件
document.addEventListener('DOMContentLoaded', function() {
    // 侧边栏切换功能
    const sidebarControl = document.getElementById('sidebar-control');
    const sidebar = document.getElementById('sidebar');
    const main = document.querySelector('.main');
    
    if (sidebarControl && sidebar) {
        sidebarControl.addEventListener('click', function() {
            sidebar.classList.toggle('hidden');
            main.classList.toggle('col-xs-offset-5');
        });
    }
    
    // 表单验证
    const forms = document.querySelectorAll('form');
    forms.forEach(function(form) {
        form.addEventListener('submit', function(e) {
            const requiredFields = form.querySelectorAll('[required]');
            let valid = true;
            
            requiredFields.forEach(function(field) {
                if (!field.value.trim()) {
                    valid = false;
                    field.classList.add('error');
                } else {
                    field.classList.remove('error');
                }
            });
            
            if (!valid) {
                e.preventDefault();
                alert('请填写所有必填字段');
            }
        });
    });
    
    // 图片加载失败处理 - 移除不存在的图片引用
    const images = document.querySelectorAll('img');
    images.forEach(function(img) {
        img.addEventListener('error', function() {
            this.alt = '图片加载失败';
        });
    });
});