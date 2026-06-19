from django.urls import path
from django.contrib.auth.views import LogoutView
from . import views

app_name = 'detector'

urlpatterns = [
    path('', views.DashboardView.as_view(), name='dashboard'),
    path('zdarzenia/', views.EventListView.as_view(), name='event_list'),
    path('zdarzenia/<int:pk>/', views.EventDetailView.as_view(), name='event_detail'),
    path('login/', views.CustomLoginView.as_view(), name='login'),
    path('logout/', LogoutView.as_view(), name='logout'),
]
