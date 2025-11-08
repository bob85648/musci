# recommend_musics.py
import numpy as np
from datetime import datetime, timedelta
from django.db.models import Avg, Count, F, Q, Max
from django.utils import timezone
from user.models import User, Music, Rate, Tags

# ========== 工具函数 ==========

def safe_divide(a, b, default=0.0):
    """安全除法，避免除零错误"""
    return a / b if b != 0 else default


def weighted_average(scores, weights=None):
    """加权平均计算"""
    if not scores:
        return []
    if weights is None:
        weights = [1.0] * len(scores)
    total_weight = sum(weights)
    if total_weight == 0:
        return []
    # 计算加权分数
    weighted_scores = {}
    for score_dict, weight in zip(scores, weights):
        for item_id, score in score_dict.items():
            if item_id not in weighted_scores:
                weighted_scores[item_id] = [0.0, 0.0]  # [加权分数总和, 权重总和]
            weighted_scores[item_id][0] += score * weight
            weighted_scores[item_id][1] += weight
    
    # 计算最终加权平均分
    result = {item_id: score_sum / weight_sum \
              for item_id, (score_sum, weight_sum) in weighted_scores.items()}
    return result


# ========== 基于用户的协同过滤推荐 ==========
def recommend_by_user_id(user_id, top_n=10):
    # 获取所有评分数据
    rates = Rate.objects.all().values("user_id", "music_id", "mark", "create_time")
    if not rates:
        return Music.objects.all()[:top_n]  # 无评分记录，直接返回前N首音乐

    # 构建 用户-音乐 评分字典，并添加时间衰减
    user_music_dict = {}
    now = timezone.now()
    for r in rates:
        # 计算时间衰减因子，越新的评分权重越高
        days_since_rating = (now - r["create_time"]).days
        time_decay = np.exp(-days_since_rating / 180.0)  # 半年衰减到约50%
        weighted_mark = r["mark"] * time_decay
        
        user_music_dict.setdefault(r["user_id"], {})[r["music_id"]] = weighted_mark

    if user_id not in user_music_dict:
        return recommend_popular(top_n)  # 用户没有评分 → 热门推荐兜底

    # 计算当前用户与其他用户的相似度（改进的余弦相似度，添加用户评分偏差修正）
    target_ratings = user_music_dict[user_id]
    similarities = []
    
    # 计算目标用户的平均评分
    target_avg = np.mean(list(target_ratings.values()))
    
    for other_user, ratings in user_music_dict.items():
        if other_user == user_id:
            continue
        
        # 找共同评分音乐
        common = set(target_ratings.keys()) & set(ratings.keys())
        if not common:
            continue
        
        # 计算其他用户的平均评分
        other_avg = np.mean(list(ratings.values()))
        
        # 计算偏差修正后的评分向量
        v1 = np.array([target_ratings[m] - target_avg for m in common])
        v2 = np.array([ratings[m] - other_avg for m in common])
        
        # 计算余弦相似度
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        if norm_v1 > 0 and norm_v2 > 0:
            sim = np.dot(v1, v2) / (norm_v1 * norm_v2)
            # 添加共同评分数量的权重，提高相似度可靠性
            common_count = len(common)
            reliability = min(common_count / 10.0, 1.0)  # 最多10个共同评分就认为足够可靠
            sim *= reliability
            similarities.append((other_user, sim))

    if not similarities:
        return recommend_popular(top_n)

    # 相似度阈值过滤，只选择相似度高的用户
    similarities.sort(key=lambda x: x[1], reverse=True)
    threshold = max(0.3, similarities[min(10, len(similarities)-1)][1])  # 动态阈值
    top_users = [(u, sim) for u, sim in similarities if sim > threshold] or similarities[:10]

    # 汇总他们喜欢但目标用户没听过的音乐，使用相似度作为权重
    target_listened = set(target_ratings.keys())
    candidate_scores = {}
    
    for u, sim in top_users:
        for m, score in user_music_dict[u].items():
            if m not in target_listened:
                # 根据用户相似度加权计算推荐分数
                candidate_scores[m] = candidate_scores.get(m, 0) + score * sim

    if not candidate_scores:
        return recommend_popular(top_n)

    # 选出得分最高的音乐
    sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
    music_ids = [m for m, _ in sorted_candidates[:top_n]]
    return Music.objects.filter(id__in=music_ids)


# ========== 热门推荐 ==========
def recommend_popular(top_n=10):
    """根据平均评分 + 评分数量 + 时间因素综合推荐"""
    # 获取当前时间
    now = timezone.now()
    # 只考虑最近一年的评分
    one_year_ago = now - timedelta(days=365)
    
    # 计算加权热门度分数：平均评分 * 评分数量的平方根 * 时间衰减因子
    popular = Rate.objects.filter(create_time__gte=one_year_ago).values("music_id").annotate(
        avg_mark=Avg("mark"),
        count_mark=Count("id"),
        latest_time=Max("create_time")  # 将Avg改为Max，获取最新评分时间
    )
    
    # 计算每个音乐的热门分数
    popular_scores = {}
    for item in popular:
        music_id = item["music_id"]
        avg_mark = item["avg_mark"]
        count_mark = item["count_mark"]
        latest_time = item["latest_time"]
        
        # 计算时间衰减因子
        days_since_latest = (now - latest_time).days
        time_decay = np.exp(-days_since_latest / 90.0)  # 3个月衰减到约37%
        
        # 计算热门分数
        popularity_score = avg_mark * np.sqrt(count_mark) * time_decay
        popular_scores[music_id] = popularity_score
    
    # 按热门分数排序
    sorted_popular = sorted(popular_scores.items(), key=lambda x: x[1], reverse=True)
    ids = [m for m, _ in sorted_popular[:top_n]]
    
    if not ids:
        # 如果没有足够的评分数据，返回收藏最多的音乐
        top_collected = Music.objects.annotate(collect_count=Count('collect')).order_by('-collect_count')[:top_n]
        return top_collected
        
    return Music.objects.filter(id__in=ids)


# ========== 基于物品的协同过滤 ==========
def recommend_by_item_id(user_id, top_n=10):
    """改进的ItemCF：考虑用户评分和时间因素"""
    # 获取用户评分过的音乐，包含评分和时间
    user_ratings = Rate.objects.filter(user_id=user_id).values_list("music_id", "mark", "create_time")
    if not user_ratings:
        return recommend_popular(top_n)
        
    user_rated_ids = [r[0] for r in user_ratings]
    
    # 构建用户评分字典，包含时间衰减
    user_rating_dict = {}
    now = timezone.now()
    
    for music_id, mark, create_time in user_ratings:
        # 计算时间衰减因子，越新的评分权重越高
        days_since_rating = (now - create_time).days
        time_decay = np.exp(-days_since_rating / 180.0)  # 半年衰减到约50%
        weighted_mark = mark * time_decay
        user_rating_dict[music_id] = weighted_mark
    
    # 计算物品相似度和推荐分数
    item_similarities = {}
    candidate_scores = {}
    
    # 对每个用户评分过的音乐，找到相似音乐
    for music_id, weighted_mark in user_rating_dict.items():
        # 找到也给这首歌评分的用户
        co_rated_users = Rate.objects.filter(music_id=music_id).values_list('user_id', flat=True)
        
        # 找到这些用户评分的其他音乐
        co_rated_musics = Rate.objects.filter(
            user_id__in=co_rated_users
        ).exclude(
            music_id__in=user_rated_ids
        ).values('music_id', 'user_id', 'mark')
        
        # 计算相关音乐的分数
        temp_scores = {}
        for item in co_rated_musics:
            related_music_id = item['music_id']
            related_user_id = item['user_id']
            related_mark = item['mark']
            
            # 计算用户对当前音乐和相关音乐的评分相似度
            # 先找该用户对当前音乐的评分
            user_music_rating = Rate.objects.filter(user_id=related_user_id, music_id=music_id).values_list('mark', flat=True).first()
            if user_music_rating:
                # 计算两个评分之间的相似性（简化为评分差值的倒数）
                rating_diff = abs(user_music_rating - related_mark)
                similarity = 1.0 / (1.0 + rating_diff)
                
                # 更新临时分数
                if related_music_id not in temp_scores:
                    temp_scores[related_music_id] = [0.0, 0.0]  # [总分数, 权重和]
                temp_scores[related_music_id][0] += similarity * related_mark
                temp_scores[related_music_id][1] += similarity
        
        # 计算最终分数并应用用户评分的权重
        for related_music_id, (total_score, total_weight) in temp_scores.items():
            if total_weight > 0:
                final_score = (total_score / total_weight) * weighted_mark
                if related_music_id not in candidate_scores:
                    candidate_scores[related_music_id] = [0.0, 0.0]  # [总推荐分数, 源音乐数量]
                candidate_scores[related_music_id][0] += final_score
                candidate_scores[related_music_id][1] += 1
    
    # 计算最终推荐分数
    final_scores = {}
    for music_id, (total_score, source_count) in candidate_scores.items():
        # 考虑来源音乐数量的权重
        source_weight = min(source_count / 5.0, 1.0)  # 最多5个源音乐就认为足够可靠
        final_scores[music_id] = total_score * source_weight
    
    # 排序并返回结果
    if not final_scores:
        return recommend_popular(top_n)
    
    sorted_items = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
    music_ids = [m for m, _ in sorted_items[:top_n]]
    return Music.objects.filter(id__in=music_ids)


# ========== 基于内容的推荐 ==========
def recommend_by_content(user_id, top_n=10):
    """基于音乐标签的内容推荐"""
    # 获取用户喜欢的音乐标签
    user_ratings = Rate.objects.filter(user_id=user_id, mark__gte=4).values_list('music_id', flat=True)
    user_liked_musics = list(user_ratings)
    
    if not user_liked_musics:
        # 如果用户没有高评分的音乐，返回热门推荐
        return recommend_popular(top_n)
    
    # 获取这些音乐的标签
    tags = Tags.objects.filter(music__id__in=user_liked_musics).values_list('id', flat=True)
    tag_ids = list(tags)
    
    if not tag_ids:
        return recommend_popular(top_n)
    
    # 查找包含相同标签的其他音乐
    content_recommendations = Music.objects.filter(
        tags__id__in=tag_ids
    ).exclude(
        id__in=user_liked_musics  # 使用exclude替代not_in
    ).annotate(
        # 计算标签匹配数量作为分数
        tag_match_count=Count('tags', filter=Q(tags__id__in=tag_ids))
    ).order_by('-tag_match_count')[:top_n * 2]

    # 如果结果不够，补充热门推荐
    if len(content_recommendations) < top_n:
        popular_musics = recommend_popular(top_n * 2)
        # 合并结果并去重
        all_musics = list(content_recommendations) + [m for m in popular_musics if m not in content_recommendations]
        content_recommendations = all_musics[:top_n]
    else:
        content_recommendations = content_recommendations[:top_n]
    
    return content_recommendations


# ========== 混合推荐策略 ==========
def hybrid_recommend(user_id, top_n=10):
    """混合多种推荐算法的结果"""
    try:
        # 获取不同推荐算法的结果
        user_based_result = recommend_by_user_id(user_id, top_n * 2)  # 获取更多结果用于混合
        item_based_result = recommend_by_item_id(user_id, top_n * 2)
        content_based_result = recommend_by_content(user_id, top_n * 2)
        
        # 为每种推荐结果分配权重分数
        user_based_scores = {music.id: (top_n * 2 - i) * 0.4 \
                            for i, music in enumerate(user_based_result)}
        item_based_scores = {music.id: (top_n * 2 - i) * 0.3 \
                            for i, music in enumerate(item_based_result)}
        content_based_scores = {music.id: (top_n * 2 - i) * 0.3 \
                               for i, music in enumerate(content_based_result)}
        
        # 合并分数
        all_scores = {}
        for scores in [user_based_scores, item_based_scores, content_based_scores]:
            for music_id, score in scores.items():
                all_scores[music_id] = all_scores.get(music_id, 0) + score
        
        # 获取用户已经评分或收藏的音乐，避免重复推荐
        user_rated = Rate.objects.filter(user_id=user_id).values_list('music_id', flat=True)
        user_collected = Music.objects.filter(collect=user_id).values_list('id', flat=True)
        user_interacted = set(list(user_rated) + list(user_collected))
        
        # 过滤已交互的音乐并排序
        filtered_scores = {music_id: score for music_id, score in all_scores.items() \
                          if music_id not in user_interacted}
        
        if not filtered_scores:
            return recommend_popular(top_n)
        
        # 按分数排序
        sorted_scores = sorted(filtered_scores.items(), key=lambda x: x[1], reverse=True)
        music_ids = [m for m, _ in sorted_scores[:top_n]]
        
        return Music.objects.filter(id__in=music_ids)
    except Exception as e:
        print("混合推荐出错: {}".format(e))
        # 出错时返回热门推荐兜底
        return recommend_popular(top_n)