from django.db import models
from django.utils import timezone
class DogSession(models.Model):
    """
    Pojedyncza 'wizyta' psa - od pierwszej do ostatniej detekcji
    w ramach krotkiego odstepu czasu (patrz logika w widoku importu).
    """
    start_time = models.DateTimeField(default=timezone.now)
    end_time = models.DateTimeField(null=True, blank=True)
    duration_sec = models.FloatField(null=True, blank=True)


    class Meta:
        ordering = ['-start_time']

    def close(self):
        self.end_time = timezone.now()
        self.duration_sec = (self.end_time - self.start_time).total_seconds()
        self.save()

    @property
    def duration_display(self):
        if self.duration_sec is None:
            return 'W trakcie...'
        m = int(self.duration_sec // 60)
        s = int(self.duration_sec % 60)
        return '{}m {}s'.format(m, s)

    def __str__(self):
        return 'Sesja {} ({})'.format(self.start_time.strftime('%Y-%m-%d %H:%M'), self.duration_display)


class DogEvent(models.Model):
    """
    Pojedyncza detekcja psa. Mapuje 1:1 na wiersz z
    /opt/dog/logs/detections.csv (timestamp, confidence, snapshot, frame_number).
    """
    session = models.ForeignKey(DogSession, on_delete=models.CASCADE, related_name='events', null=True, blank=True)
    detected_at = models.DateTimeField(default=timezone.now, db_index=True)
    confidence = models.FloatField()
    frame_number = models.IntegerField(null=True, blank=True)
    # ImageField wskazuje wzgledem MEDIA_ROOT (czyli /opt/dog/snapshots)
    # Zapisujemy wzgledna sciezke: 'dogs/dog_20260618_141500_conf_87.jpg'
    snapshot = models.ImageField(upload_to='dogs/', blank=True, null=True)


    class Meta:
        ordering = ['-detected_at']
        indexes = [models.Index(fields=['detected_at']), models.Index(fields=['confidence']),]

    @property
    def confidence_pct(self):
        return '{:.1f}%'.format(self.confidence * 100)

    def __str__(self):
        return 'Pies {} @ {}'.format(self.confidence_pct, self.detected_at.strftime('%Y-%m-%d %H:%M:%S'))
