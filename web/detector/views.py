from django.contrib.auth.mixins import LoginRequiredMixin
from django.contrib.auth.views import LoginView, LogoutView
from django.views.generic import ListView, DetailView, TemplateView
from django.db.models import Avg
from django.utils import timezone
from datetime import timedelta

from .models import DogEvent, DogSession


class CustomLoginView(LoginView):
    template_name = 'detector/login.html'


class EventListView(LoginRequiredMixin, ListView):
    model = DogEvent
    template_name = 'detector/event_list.html'
    context_object_name = 'events'
    paginate_by = 24

    def get_queryset(self):
        qs = super().get_queryset()
        min_conf = self.request.GET.get('min_conf')
        if min_conf:
            try:
                qs = qs.filter(confidence__gte=float(min_conf))
            except ValueError:
                pass
        return qs


class EventDetailView(LoginRequiredMixin, DetailView):
    model = DogEvent
    template_name = 'detector/event_detail.html'
    context_object_name = 'event'


class DashboardView(LoginRequiredMixin, TemplateView):
    template_name = 'detector/dashboard.html'

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        last_24h = timezone.now() - timedelta(hours=24)
        last_7d = timezone.now() - timedelta(days=7)

        ctx['total_events'] = DogEvent.objects.count()
        ctx['events_24h'] = DogEvent.objects.filter(detected_at__gte=last_24h).count()
        ctx['events_7d'] = DogEvent.objects.filter(detected_at__gte=last_7d).count()
        ctx['avg_confidence'] = (DogEvent.objects.aggregate(a=Avg('confidence'))['a'] or 0) * 100
        ctx['last_event'] = DogEvent.objects.order_by('-detected_at').first()
        ctx['total_sessions'] = DogSession.objects.count()
        ctx['recent_events'] = DogEvent.objects.order_by('-detected_at')[:8]

        by_day = []
        for i in range(6, -1, -1):
            dzien = (timezone.now() - timedelta(days=i)).date()
            liczba = DogEvent.objects.filter(detected_at__date=dzien).count()
            by_day.append({'dzien': dzien.strftime('%d.%m'), 'liczba': liczba})
        ctx['by_day'] = by_day
        ctx['max_by_day'] = max([d['liczba'] for d in by_day], default=1) or 1
        return ctx
